# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for DeepSeek-V4.1 compact 8-token candidate block wiring."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import types
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
MXFP4_INDEXER_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "components" / "mxfp4_indexer.py"
)
MXFP4_FIXTURE_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "fixtures" / "mxfp4_indexer.py"
)
ATTENTION_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "attention.py"
)
BOOTSTRAP_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "bootstrap.py"
)
DECODER_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"
)


class _StubTensor:
    def __init__(self, shape, dtype="int32", device="cuda:0", strides=None, data=None):
        self.shape = tuple(int(d) for d in shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = device
        if strides is None:
            s = []
            acc = 1
            for dim in reversed(self.shape):
                s.append(acc)
                acc *= max(dim, 1)
            self._strides = tuple(reversed(s))
        else:
            self._strides = tuple(int(v) for v in strides)
        numel = 1
        for dim in self.shape:
            numel *= dim
        self._data = list(data) if data is not None else [0] * numel

    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]

    def is_contiguous(self):
        return True

    def fill_(self, value):
        self._data = [value] * len(self._data)
        return self

    def normal_(self, *args, **kwargs):
        del args, kwargs
        return self

    def zero_(self):
        return self.fill_(0)

    def copy_(self, other):
        if isinstance(other, _StubTensor):
            if len(other._data) == len(self._data):
                self._data = list(other._data)
            elif len(self.shape) == 2 and len(other._data) == self.shape[1]:
                self._data = list(other._data) * self.shape[0]
            else:
                self._data = list(other._data[: len(self._data)])
        return self

    def __getitem__(self, key):
        if key is None:
            return _StubTensor(
                (1, *self.shape),
                dtype=self.dtype,
                device=self.device,
                data=self._data,
            )
        return self

    def __lt__(self, other):
        return _StubTensor(
            self.shape,
            dtype="bool",
            device=self.device,
            data=[v < other for v in self._data],
        )

    def __mod__(self, other):
        return _StubTensor(
            self.shape,
            dtype=self.dtype,
            device=self.device,
            data=[v % other for v in self._data],
        )

    def __mul__(self, other):
        return _StubTensor(
            self.shape,
            dtype=self.dtype,
            device=self.device,
            data=[v * other for v in self._data],
        )

    def __rmul__(self, other):
        return self.__mul__(other)


def _make_stub_torch():
    mod = types.ModuleType("torch")
    mod.Tensor = _StubTensor
    mod.uint8 = "uint8"
    mod.int32 = "int32"
    mod.float32 = "float32"
    mod.bfloat16 = "bfloat16"

    class _Generator:
        def __init__(self, device=None):
            self.device = device

        def manual_seed(self, seed):
            self.seed = seed
            return self

    mod.Generator = _Generator
    mod.zeros = lambda shape, dtype="float32", device="cuda:0": _StubTensor(
        shape, dtype=dtype, device=device
    )
    mod.full = lambda shape, fill, dtype="float32", device="cuda:0": _StubTensor(
        shape, dtype=dtype, device=device
    ).fill_(fill)
    mod.empty = lambda shape, dtype="float32", device="cuda:0": _StubTensor(
        shape, dtype=dtype, device=device
    )
    mod.empty_like = lambda t: _StubTensor(
        t.shape, dtype=t.dtype, device=t.device, strides=t._strides
    )
    mod.empty_strided = (
        lambda shape, strides, dtype="float32", device="cuda:0": _StubTensor(
            shape, dtype=dtype, device=device, strides=strides
        )
    )
    mod.randn = lambda shape, dtype="float32", device="cuda:0", generator=None: (
        _StubTensor(shape, dtype=dtype, device=device)
    )

    def _arange(*args, dtype="int32", device="cuda:0"):
        vals = list(range(*args))
        return _StubTensor((len(vals),), dtype=dtype, device=device, data=vals)

    mod.arange = _arange

    def _where(cond, x, y):
        x_vals = x._data if isinstance(x, _StubTensor) else [x] * len(cond._data)
        y_vals = y._data if isinstance(y, _StubTensor) else [y] * len(cond._data)
        out = [xv if c else yv for c, xv, yv in zip(cond._data, x_vals, y_vals)]
        return _StubTensor(cond.shape, dtype="int32", device=cond.device, data=out)

    mod.where = _where

    lib = types.ModuleType("torch.library")

    def _custom_op(name, mutates_args=()):
        del name, mutates_args

        def _dec(fn):
            fn.register_fake = lambda fake_fn: fake_fn
            return fn

        return _dec

    lib.custom_op = _custom_op
    mod.library = lib
    return mod


def _load_isolated_modules(*, dsa_supports_compact: bool | None):
    """Load real mxfp4_indexer component & fixture against lightweight stubs."""
    saved = dict(sys.modules)
    recorded_caps: list[dict] = []
    recorded_cache_keys: list[object] = []

    stub_torch = _make_stub_torch()
    dsa = types.ModuleType("b12x.attention.dsa_indexer")
    if dsa_supports_compact is not None:
        dsa.supports_compact_block_candidates = lambda: bool(dsa_supports_compact)

    def _caps(**kwargs):
        recorded_caps.append(dict(kwargs))
        return types.SimpleNamespace(**kwargs)

    dsa.Caps = _caps
    dsa.bind = lambda plan, **kwargs: kwargs
    dsa.invocation_from_tensors = lambda caps, **kwargs: kwargs
    dsa.plan = lambda caps, invocation=None: types.SimpleNamespace(
        request=lambda **kwargs: kwargs, handle=1, caps=caps
    )

    b12x_mod = types.ModuleType("b12x")
    b12x_attn = types.ModuleType("b12x.attention")
    b12x_attn.dsa_indexer = dsa
    b12x_prep = types.ModuleType("b12x.preparation")
    b12x_prep.PreparedCall = lambda **kwargs: types.SimpleNamespace(**kwargs)
    b12x_prep.require_prepared = lambda plan, op, dev: None
    b12x_prep_types = types.ModuleType("b12x.preparation.types")
    b12x_prep_types.plan_from_handle = lambda h: h

    ign = types.ModuleType("ignition")
    ign_prep = types.ModuleType("ignition.preparation")
    ign_ex = types.ModuleType("ignition.preparation.examples")
    ign_ex.declaration_tensor = (
        lambda examples, role, shape, dtype, dev: _StubTensor(
            shape, dtype=dtype, device=dev
        )
    )
    ign_scratch = types.ModuleType("ignition.preparation.scratch")
    ign_scratch.planned_scratch = lambda specs, ws: ()
    ign_scratch.prime_owners = lambda *args: args
    ign_tuning = types.ModuleType("ignition.preparation.tuning")
    ign_tuning.declare = lambda session, reqs: None
    ign_tuning.register_finalizer = lambda session, fn, **kw: None

    def _benchmark_resource(session, key, factory):
        del session
        recorded_cache_keys.append(key)
        return factory()

    ign_tuning.benchmark_resource = _benchmark_resource

    hr = types.ModuleType("hyperflare_recipes")
    hr.__path__ = []
    hr_fixtures = types.ModuleType("hyperflare_recipes.fixtures")
    hr_fixtures.__path__ = []
    hr_components = types.ModuleType("hyperflare_recipes.components")
    hr_components.__path__ = []

    injected = {
        "torch": stub_torch,
        "torch.library": stub_torch.library,
        "b12x": b12x_mod,
        "b12x.attention": b12x_attn,
        "b12x.attention.dsa_indexer": dsa,
        "b12x.preparation": b12x_prep,
        "b12x.preparation.types": b12x_prep_types,
        "ignition": ign,
        "ignition.preparation": ign_prep,
        "ignition.preparation.examples": ign_ex,
        "ignition.preparation.scratch": ign_scratch,
        "ignition.preparation.tuning": ign_tuning,
        "hyperflare_recipes": hr,
        "hyperflare_recipes.fixtures": hr_fixtures,
        "hyperflare_recipes.components": hr_components,
    }
    try:
        sys.modules.update(injected)

        fix_spec = importlib.util.spec_from_file_location(
            "hyperflare_recipes.fixtures.mxfp4_indexer", MXFP4_FIXTURE_PATH
        )
        assert fix_spec is not None and fix_spec.loader is not None
        fix_mod = importlib.util.module_from_spec(fix_spec)
        sys.modules[fix_spec.name] = fix_mod
        fix_spec.loader.exec_module(fix_mod)

        comp_spec = importlib.util.spec_from_file_location(
            "hyperflare_recipes.components.mxfp4_indexer", MXFP4_INDEXER_PATH
        )
        assert comp_spec is not None and comp_spec.loader is not None
        comp_mod = importlib.util.module_from_spec(comp_spec)
        sys.modules[comp_spec.name] = comp_mod
        comp_spec.loader.exec_module(comp_mod)
        return comp_mod, fix_mod, recorded_caps, recorded_cache_keys
    finally:
        sys.modules.clear()
        sys.modules.update(saved)


class CompactBlockCandidatesStaticTest(unittest.TestCase):
    def _base_tensors(self, rows=16, pages=32, page_size=64):
        return dict(
            query=_StubTensor((rows, 32, 128), dtype="bfloat16"),
            weights=_StubTensor((rows, 32), dtype="bfloat16"),
            cache=_StubTensor((pages, page_size * 68), dtype="uint8"),
            pages=_StubTensor((rows, pages), dtype="int32"),
            lengths=_StubTensor((rows,), dtype="int32"),
            active=_StubTensor((1,), dtype="int32"),
            output=_StubTensor((rows, 512), dtype="int32"),
        )

    def test_capability_probe_and_buffer_width_fallback(self):
        comp_on, _, _, _ = _load_isolated_modules(dsa_supports_compact=True)
        self.assertTrue(comp_on.supports_compact_block_candidates())
        self.assertEqual(comp_on.mxfp4_candidate_buffer_width(), 2048)

        comp_off, _, _, _ = _load_isolated_modules(dsa_supports_compact=False)
        self.assertFalse(comp_off.supports_compact_block_candidates())
        self.assertEqual(comp_off.mxfp4_candidate_buffer_width(), 16384)

        comp_missing, _, _, _ = _load_isolated_modules(dsa_supports_compact=None)
        self.assertFalse(comp_missing.supports_compact_block_candidates())
        self.assertEqual(comp_missing.mxfp4_candidate_buffer_width(), 16384)

    def test_prepared_indexer_compact_and_legacy_caps_resolution(self):
        comp, _, caps_log, _ = _load_isolated_modules(dsa_supports_compact=True)
        t = self._base_tensors(rows=16)

        # Compact producer (2048 cols) auto-resolves candidate_block_size=8.
        prod = comp.PreparedMXFP4Indexer(
            t["query"], t["weights"], t["cache"], t["pages"], t["lengths"],
            t["active"], t["output"], page_size=64, session=None, name="p",
            workspace=None,
            candidates_out=_StubTensor((16, 2048), dtype="int32"),
            counts_out=_StubTensor((16,), dtype="int32"),
        )
        self.assertEqual(prod.candidate_block_size, 8)
        self.assertEqual(caps_log[-1]["candidate_topk_blocks"], 2048)
        self.assertEqual(caps_log[-1]["max_candidates"], 0)
        self.assertEqual(caps_log[-1]["candidate_block_size"], 8)

        # Compact consumer (2048 cols) auto-resolves candidate_block_size=8.
        cons = comp.PreparedMXFP4Indexer(
            t["query"], t["weights"], t["cache"], t["pages"], t["lengths"],
            t["active"], t["output"], page_size=64, session=None, name="c",
            workspace=None,
            candidates=_StubTensor((16, 2048), dtype="int32"),
            counts=_StubTensor((16,), dtype="int32"),
        )
        self.assertEqual(cons.candidate_block_size, 8)
        self.assertEqual(caps_log[-1]["max_candidates"], 16384)
        self.assertEqual(caps_log[-1]["candidate_topk_blocks"], 0)
        self.assertEqual(caps_log[-1]["candidate_block_size"], 8)

        # Legacy 16384 producer omits candidate_block_size from Caps for backwards compatibility.
        legacy_prod = comp.PreparedMXFP4Indexer(
            t["query"], t["weights"], t["cache"], t["pages"], t["lengths"],
            t["active"], t["output"], page_size=64, session=None, name="lp",
            workspace=None,
            candidates_out=_StubTensor((16, 16384), dtype="int32"),
            counts_out=_StubTensor((16,), dtype="int32"),
        )
        self.assertEqual(legacy_prod.candidate_block_size, 1)
        self.assertEqual(caps_log[-1]["candidate_topk_blocks"], 2048)
        self.assertNotIn("candidate_block_size", caps_log[-1])

        # Explicit candidate_block_size=1 with 2048-col consumer stays token-indexed.
        explicit_tok = comp.PreparedMXFP4Indexer(
            t["query"], t["weights"], t["cache"], t["pages"], t["lengths"],
            t["active"], t["output"], page_size=64, session=None, name="et",
            workspace=None,
            candidates=_StubTensor((16, 2048), dtype="int32"),
            counts=_StubTensor((16,), dtype="int32"),
            candidate_block_size=1,
        )
        self.assertEqual(explicit_tok.candidate_block_size, 1)
        self.assertEqual(caps_log[-1]["max_candidates"], 2048)
        self.assertNotIn("candidate_block_size", caps_log[-1])

        # Validation guards.
        with self.assertRaises(ValueError):
            comp.PreparedMXFP4Indexer(
                t["query"], t["weights"], t["cache"], t["pages"], t["lengths"],
                t["active"], t["output"], page_size=64, session=None, name="bad1",
                workspace=None, candidate_block_size=8,
            )
        with self.assertRaises(ValueError):
            comp.PreparedMXFP4Indexer(
                t["query"], t["weights"], t["cache"], t["pages"], t["lengths"],
                t["active"], t["output"], page_size=64, session=None, name="bad2",
                workspace=None,
                candidates=_StubTensor((16, 2048), dtype="int32"),
                counts=_StubTensor((16,), dtype="int32"),
                candidate_block_size=4,
            )

        # Reject compact mode when installed b12x lacks support.
        comp_old, _, _, _ = _load_isolated_modules(dsa_supports_compact=None)
        with self.assertRaises(ValueError):
            comp_old.PreparedMXFP4Indexer(
                t["query"], t["weights"], t["cache"], t["pages"], t["lengths"],
                t["active"], t["output"], page_size=64, session=None, name="old",
                workspace=None,
                candidates_out=_StubTensor((16, 2048), dtype="int32"),
                counts_out=_StubTensor((16,), dtype="int32"),
            )

    def test_fixture_populates_in_bounds_compact_blocks_and_keys_cache(self):
        _, fix_mod, _, cache_keys = _load_isolated_modules(dsa_supports_compact=True)
        rows = 4

        def _make_original(cand_width, pages):
            return dict(
                q_mxfp4=_StubTensor((rows, 32, 64), dtype="uint8"),
                q_scales=_StubTensor((rows, 32, 4), dtype="uint8"),
                query_weights=_StubTensor((rows, 32), dtype="bfloat16"),
                index_k_cache=_StubTensor((pages, 64 * 68), dtype="uint8"),
                page_table=_StubTensor((rows, pages), dtype="int32"),
                cache_lengths=_StubTensor((rows,), dtype="int32"),
                active_width=_StubTensor((1,), dtype="int32"),
                output_indices=_StubTensor((rows, 512), dtype="int32"),
                candidate_indices=_StubTensor((rows, cand_width), dtype="int32"),
                candidate_lengths=_StubTensor((rows,), dtype="int32"),
                candidate_output=None,
                candidate_output_lengths=None,
            )

        # Small context: 16 pages * 64 tokens = 1024 tokens = 128 compact 8-token blocks.
        small_state = types.SimpleNamespace(
            caps=types.SimpleNamespace(
                max_page_table_width=16, page_size=64, candidate_block_size=8
            ),
            quantize_query=lambda q, q_mxfp4, q_scales: None,
            write_index_keys=lambda keys, index_k_cache, slot_mapping: None,
        )
        small_orig = _make_original(2048, 16)
        small_in = fix_mod.acquire_inputs(small_state, small_orig, session=None)
        row0 = small_in.arguments["candidate_indices"]._data[:2048]
        self.assertEqual(row0[:128], list(range(128)))
        self.assertTrue(all(v == -1 for v in row0[128:]))
        self.assertEqual(small_in.arguments["candidate_lengths"]._data, [128] * rows)

        # Large context: 512 pages * 64 tokens = 32768 tokens = 4096 blocks -> saturates 2048.
        large_state = types.SimpleNamespace(
            caps=types.SimpleNamespace(
                max_page_table_width=512, page_size=64, candidate_block_size=8
            ),
            quantize_query=lambda q, q_mxfp4, q_scales: None,
            write_index_keys=lambda keys, index_k_cache, slot_mapping: None,
        )
        large_in = fix_mod.acquire_inputs(large_state, _make_original(2048, 512), session=None)
        lrow0 = large_in.arguments["candidate_indices"]._data[:2048]
        self.assertEqual(lrow0, list(range(2048)))
        self.assertEqual(large_in.arguments["candidate_lengths"]._data, [2048] * rows)

        # Expanded mode (candidate_block_size=1) with same (rows, 2048) shape gets distinct key & token IDs.
        tok_state = types.SimpleNamespace(
            caps=types.SimpleNamespace(
                max_page_table_width=16, page_size=64, candidate_block_size=1
            ),
            quantize_query=lambda q, q_mxfp4, q_scales: None,
            write_index_keys=lambda keys, index_k_cache, slot_mapping: None,
        )
        tok_in = fix_mod.acquire_inputs(tok_state, small_orig, session=None)
        trow0 = tok_in.arguments["candidate_indices"]._data[:2048]
        self.assertEqual(trow0[:1024], list(range(1024)))
        self.assertTrue(all(v == -1 for v in trow0[1024:]))
        self.assertEqual(tok_in.arguments["candidate_lengths"]._data, [1024] * rows)
        self.assertNotEqual(cache_keys[0], cache_keys[-1])

    def test_attention_bootstrap_decoder_wiring_and_zero_env_flags(self):
        attn_src = ATTENTION_PATH.read_text(encoding="utf-8")
        bs_src = BOOTSTRAP_PATH.read_text(encoding="utf-8")
        dec_src = DECODER_PATH.read_text(encoding="utf-8")
        comp_src = MXFP4_INDEXER_PATH.read_text(encoding="utf-8")
        fix_src = MXFP4_FIXTURE_PATH.read_text(encoding="utf-8")

        self.assertIn("mxfp4_candidate_buffer_width()", attn_src)
        self.assertNotIn('("attn.candidates", (candidates, 16384)', attn_src)
        self.assertIn("candidate_block_size=cand_block_size", attn_src)
        self.assertIn(
            "cand_block_size = 8 if supports_compact_block_candidates() else 1",
            attn_src,
        )
        self.assertIn("mxfp4_candidate_buffer_width()", bs_src)
        self.assertNotIn('"attn.candidates", (rows, 16384)', bs_src)
        # decoder.py inherits AttentionScratch.candidates width directly.
        self.assertIn("candidates_out=source.attention.candidates[:query_rows]", dec_src)

        # No new env flags in component or fixture.
        for path, src in ((MXFP4_INDEXER_PATH, comp_src), (MXFP4_FIXTURE_PATH, fix_src)):
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
                    self.fail(f"Unexpected env flag access {node.attr} in {path.name}")


if __name__ == "__main__":
    unittest.main()

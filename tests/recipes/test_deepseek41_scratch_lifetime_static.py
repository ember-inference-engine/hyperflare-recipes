# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs for DeepSeek V4.1 decoder scratch lifetime slabs."""

import ast
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import unittest

RECIPE_DIR = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes" / "deepseek41"
DECODER = RECIPE_DIR / "decoder.py"


def _load_scratch_lifetime():
    spec = importlib.util.spec_from_file_location(
        "deepseek41_scratch_lifetime_test_module", RECIPE_DIR / "scratch_lifetime.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_scratch_lifetime = _load_scratch_lifetime()
INTERLEAVED_KV_PAGE_BYTES = _scratch_lifetime.INTERLEAVED_KV_PAGE_BYTES
LIFETIME_SLAB_GROUPS = _scratch_lifetime.LIFETIME_SLAB_GROUPS
alias_scratch_lifetime_slabs = _scratch_lifetime.alias_scratch_lifetime_slabs
alias_decoder_hidden_declaration = _scratch_lifetime.alias_decoder_hidden_declaration
kv_page_equivalents = _scratch_lifetime.kv_page_equivalents
plan_decoder_hidden_declaration = _scratch_lifetime.plan_decoder_hidden_declaration
plan_scratch_lifetime = _scratch_lifetime.plan_scratch_lifetime


class _Storage:
    def __init__(self, identity):
        self._cdata = ("storage", identity)


class _FakeTensor:
    """Duck-typed declaration tensor for exercising key rehoming without torch."""

    def __init__(self, identity, shape=(4, 5120), dtype="bf16", device="cpu"):
        self._identity = identity
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device

    def untyped_storage(self):
        return _Storage(self._identity)

    def data_ptr(self):
        return 1000 + self._identity

    def __getitem__(self, key):
        assert isinstance(key, slice) and key.step in (None, 1)
        start = 0 if key.start is None else key.start
        stop = self.shape[0] if key.stop is None else min(key.stop, self.shape[0])
        return _FakeTensor(
            self._identity,
            shape=(stop - start, *self.shape[1:]),
            dtype=self.dtype,
            device=self.device,
        )

    def __repr__(self):
        return f"_FakeTensor({self._identity})"


@dataclass(frozen=True)
class _FakeMHCScratch:
    normalized: object


class TestScratchLifetimePlan(unittest.TestCase):
    def test_v040_exact_declaration_bytes_and_pages(self):
        self.assertEqual(
            LIFETIME_SLAB_GROUPS,
            (
                ("scratch.embedding", ("attention_hc.normalized", "ffn_hc.normalized")),
                ("scratch.attention_output", ("scratch.mlp_output",)),
            ),
        )
        self.assertEqual(INTERLEAVED_KV_PAGE_BYTES, 113_920)

        main = plan_scratch_lifetime(4096)
        self.assertEqual(main.role_count, 5)
        self.assertEqual(main.slab_count, 2)
        self.assertEqual(main.role_bytes, 41_943_040)  # 40 MiB
        self.assertEqual(main.separate_bytes, 209_715_200)  # 200 MiB
        self.assertEqual(main.slab_bytes, 83_886_080)  # 80 MiB
        self.assertEqual(main.saved_bytes, 125_829_120)  # 120 MiB
        self.assertEqual(main.kv_page_equivalents(), 1_104)

        suffix = plan_scratch_lifetime(2048)
        self.assertEqual(suffix.role_bytes, 20_971_520)  # 20 MiB
        self.assertEqual(suffix.separate_bytes, 104_857_600)  # 100 MiB
        self.assertEqual(suffix.slab_bytes, 41_943_040)  # 40 MiB
        self.assertEqual(suffix.saved_bytes, 62_914_560)  # 60 MiB
        self.assertEqual(suffix.kv_page_equivalents(), 552)

        total = main.saved_bytes + suffix.saved_bytes
        self.assertEqual(total, 188_743_680)
        self.assertEqual(total, 180 * 1024 * 1024)
        self.assertEqual(kv_page_equivalents(total), 1_656)

    def test_plan_rejects_invalid_geometry_and_negative_savings(self):
        for bad in (0, -1, True, 1.5, "4096"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    plan_scratch_lifetime(bad)
        with self.assertRaises(ValueError):
            plan_scratch_lifetime(1, hidden_size=0)
        with self.assertRaises(ValueError):
            plan_scratch_lifetime(1, dtype_itemsize=0)
        with self.assertRaises(ValueError):
            kv_page_equivalents(-1)
        with self.assertRaises(ValueError):
            kv_page_equivalents(1, page_bytes=0)


class TestDecoderHiddenDeclarationAlias(unittest.TestCase):
    def test_v040_exact_hidden_alias_bytes_and_fallback(self):
        wide_draft = plan_decoder_hidden_declaration(1792, 1792)
        self.assertTrue(wide_draft.aliased)
        self.assertEqual(wide_draft.role_bytes, 18_350_080)  # 17.50 MiB
        self.assertEqual(wide_draft.saved_bytes, 18_350_080)
        self.assertEqual(wide_draft.kv_page_equivalents(), 161)

        narrow = plan_decoder_hidden_declaration(512, 512)
        self.assertTrue(narrow.aliased)
        self.assertEqual(narrow.role_bytes, 5_242_880)  # 5.00 MiB
        self.assertEqual(narrow.kv_page_equivalents(), 46)

        prefill = plan_decoder_hidden_declaration(4096, 16)
        self.assertTrue(prefill.aliased)
        self.assertEqual(prefill.saved_bytes, 163_840)  # 160 KiB
        self.assertEqual(plan_decoder_hidden_declaration(4096, 1).saved_bytes, 10_240)

        packed_verify = plan_decoder_hidden_declaration(1536, 4096)
        self.assertFalse(packed_verify.aliased)
        self.assertEqual(packed_verify.role_bytes, 41_943_040)  # 40 MiB
        self.assertEqual(packed_verify.saved_bytes, 0)
        self.assertEqual(packed_verify.kv_page_equivalents(), 0)

        empty = plan_decoder_hidden_declaration(2048, 0)
        self.assertTrue(empty.aliased)
        self.assertEqual((empty.role_bytes, empty.saved_bytes), (0, 0))

        for bad in (0, -1, True, 1.5, "4096"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    plan_decoder_hidden_declaration(bad, 1)
        for bad in (-1, True, 1.5, "4096"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    plan_decoder_hidden_declaration(4, bad)
        with self.assertRaises(ValueError):
            plan_decoder_hidden_declaration(4, 1, hidden_size=0)
        with self.assertRaises(ValueError):
            plan_decoder_hidden_declaration(4, 1, dtype_itemsize=0)

    def test_alias_reuses_embedding_and_drops_stale_hidden_key(self):
        embedding = _FakeTensor(1, shape=(4, 5120))
        attention_output = _FakeTensor(2, shape=(4, 5120))
        stale_hidden = _FakeTensor(7, shape=(2, 5120))
        residual = _FakeTensor(6, shape=(4, 4, 5120))
        examples = {
            ("scratch.embedding", "bf16", "cpu"): embedding,
            ("scratch.attention_output", "bf16", "cpu"): attention_output,
            ("scratch.hidden", "bf16", "cpu"): stale_hidden,
            ("scratch.residual", "bf16", "cpu"): residual,
        }
        allocations = []
        hidden = alias_decoder_hidden_declaration(
            tokens=4,
            hidden_size=5120,
            samples=2,
            examples=examples,
            embedding=embedding,
            dtype="bf16",
            allocate_hidden=lambda: allocations.append(True),
        )
        self.assertEqual(allocations, [])
        self.assertEqual(hidden.shape, (2, 5120))
        self.assertEqual(hidden.untyped_storage()._cdata, embedding.untyped_storage()._cdata)
        self.assertNotEqual(hidden.untyped_storage()._cdata, attention_output.untyped_storage()._cdata)
        self.assertEqual(
            set(examples),
            {
                ("scratch.embedding", "bf16", "cpu"),
                ("scratch.attention_output", "bf16", "cpu"),
                ("scratch.residual", "bf16", "cpu"),
            },
        )

    def test_alias_falls_back_when_samples_exceed_tokens(self):
        embedding = _FakeTensor(1, shape=(4, 5120))
        examples = {("scratch.embedding", "bf16", "cpu"): embedding}
        fallback = _FakeTensor(9, shape=(8, 5120))
        hidden = alias_decoder_hidden_declaration(
            tokens=4,
            hidden_size=5120,
            samples=8,
            examples=examples,
            embedding=embedding,
            dtype="bf16",
            allocate_hidden=lambda: fallback,
        )
        self.assertIs(hidden, fallback)
        self.assertEqual(examples, {("scratch.embedding", "bf16", "cpu"): embedding})

    def test_alias_placeholder_contract_and_fail_closed_checks(self):
        fallback = _FakeTensor(9, shape=(2, 5120))
        self.assertIs(
            alias_decoder_hidden_declaration(
                tokens=4,
                hidden_size=5120,
                samples=2,
                examples=None,
                embedding=("placeholder",),
                dtype="bf16",
                allocate_hidden=lambda: fallback,
            ),
            fallback,
        )
        bad = _FakeTensor(2, shape=(4, 5120))
        for embedding, dtype in ((_FakeTensor(2, shape=(8, 5120)), "bf16"), (bad, "fp32")):
            with self.assertRaises(ValueError):
                alias_decoder_hidden_declaration(
                    tokens=4,
                    hidden_size=5120,
                    samples=2,
                    examples=None,
                    embedding=embedding,
                    dtype=dtype,
                    allocate_hidden=lambda: fallback,
                )
        with self.assertRaises(TypeError):
            alias_decoder_hidden_declaration(
                tokens=4,
                hidden_size=5120,
                samples=2,
                examples=[],
                embedding=bad,
                dtype="bf16",
                allocate_hidden=lambda: fallback,
            )
        with self.assertRaises(TypeError):
            alias_decoder_hidden_declaration(
                tokens=4,
                hidden_size=5120,
                samples=2,
                examples=None,
                embedding=bad,
                dtype="bf16",
                allocate_hidden=None,
            )

    def test_decoder_scratch_allocate_uses_hidden_alias_without_unconditional_alloc(self):
        tree = ast.parse(DECODER.read_text())
        scratch_cls = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Scratch"
        )
        allocate = next(
            node
            for node in scratch_cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "allocate"
        )
        calls = [
            node
            for node in ast.walk(allocate)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "alias_decoder_hidden_declaration"
        ]
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(
            {kw.arg for kw in call.keywords},
            {
                "tokens",
                "hidden_size",
                "samples",
                "examples",
                "embedding",
                "dtype",
                "allocate_hidden",
            },
        )
        source = ast.get_source_segment(DECODER.read_text(), call)
        for protected in ("residual", "engram_residual"):
            self.assertNotIn(protected, source)
        self.assertIn('lambda: alloc("scratch.hidden", (samples, 5120))', source)
        self.assertIn("embedding=embedding", source)
        # The embedding backing must be established before the hidden alias.
        embedding_assign = next(
            node
            for node in allocate.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Tuple) and any(isinstance(e, ast.Name) and e.id == "embedding" for e in t.elts)
                    for t in node.targets)
        )
        self.assertLess(embedding_assign.lineno, call.lineno)


class TestScratchLifetimeAliasing(unittest.TestCase):
    def _build(self):
        embedding = _FakeTensor(1)
        attention_output = _FakeTensor(2)
        mlp_output = _FakeTensor(3)
        attn_norm = _FakeTensor(4)
        ffn_norm = _FakeTensor(5)
        residual = _FakeTensor(6)
        attn_hc = _FakeMHCScratch(normalized=attn_norm)
        ffn_hc = _FakeMHCScratch(normalized=ffn_norm)
        dtype, device = "bf16", "cpu"
        examples = {
            ("scratch.embedding", dtype, device): embedding,
            ("scratch.attention_output", dtype, device): attention_output,
            ("scratch.mlp_output", dtype, device): mlp_output,
            ("scratch.attention_hc.3", dtype, device): attn_norm,
            ("scratch.ffn_hc.3", dtype, device): ffn_norm,
            ("scratch.residual", dtype, device): residual,
        }
        return (
            embedding,
            attention_output,
            mlp_output,
            attn_hc,
            ffn_hc,
            residual,
            examples,
        )

    def test_rehomes_roles_onto_two_backings_and_drops_stale_keys(self):
        embedding, attention_output, mlp_output, attn_hc, ffn_hc, residual, examples = self._build()
        original_attn_norm = attn_hc.normalized
        result = alias_scratch_lifetime_slabs(
            tokens=4,
            hidden_size=5120,
            examples=examples,
            embedding=embedding,
            attention_output=attention_output,
            mlp_output=mlp_output,
            attention_hc=attn_hc,
            ffn_hc=ffn_hc,
        )
        out_embedding, out_attention_output, out_mlp_output, out_attn_hc, out_ffn_hc = result
        self.assertIs(out_embedding, embedding)
        self.assertIs(out_attention_output, attention_output)
        self.assertIs(out_mlp_output, attention_output)
        self.assertIs(out_attn_hc.normalized, embedding)
        self.assertIs(out_ffn_hc.normalized, embedding)
        # Original MHCScratch values are frozen/replaced, not mutated.
        self.assertIs(attn_hc.normalized, original_attn_norm)
        self.assertIsNot(attn_hc.normalized, embedding)

        self.assertEqual(
            set(examples),
            {
                ("scratch.embedding", "bf16", "cpu"),
                ("scratch.attention_output", "bf16", "cpu"),
                ("scratch.residual", "bf16", "cpu"),
            },
        )
        self.assertIs(examples[("scratch.embedding", "bf16", "cpu")], embedding)
        self.assertIs(examples[("scratch.attention_output", "bf16", "cpu")], attention_output)
        self.assertIs(examples[("scratch.residual", "bf16", "cpu")], residual)

        # Two unique backings replace five declarations.
        used = {
            out.untyped_storage()._cdata
            for out in (
                out_embedding,
                out_attention_output,
                out_mlp_output,
                out_attn_hc.normalized,
                out_ffn_hc.normalized,
            )
        }
        self.assertEqual(len(used), 2)

    def test_standalone_examples_none_aliases_without_mapping(self):
        embedding, attention_output, mlp_output, attn_hc, ffn_hc, _, _ = self._build()
        result = alias_scratch_lifetime_slabs(
            tokens=4,
            hidden_size=5120,
            examples=None,
            embedding=embedding,
            attention_output=attention_output,
            mlp_output=mlp_output,
            attention_hc=attn_hc,
            ffn_hc=ffn_hc,
        )
        self.assertEqual(result[0], embedding)
        self.assertIs(result[2], attention_output)
        self.assertIs(result[3].normalized, embedding)
        self.assertIs(result[4].normalized, embedding)

    def test_fake_declaration_placeholders_are_left_unchanged(self):
        examples = {"stub": ("role", (4, 5120), "bf16")}
        attn_hc = _FakeMHCScratch(normalized=("attn_norm",))
        ffn_hc = _FakeMHCScratch(normalized=("ffn_norm",))
        result = alias_scratch_lifetime_slabs(
            tokens=4,
            hidden_size=5120,
            examples=examples,
            embedding=("embedding",),
            attention_output=("attention_output",),
            mlp_output=("mlp_output",),
            attention_hc=attn_hc,
            ffn_hc=ffn_hc,
        )
        self.assertEqual(result, (("embedding",), ("attention_output",), ("mlp_output",), attn_hc, ffn_hc))
        self.assertEqual(examples, {"stub": ("role", (4, 5120), "bf16")})

    def test_mismatched_tensor_contract_fails_closed_before_deleting_keys(self):
        base = self._build()
        bad_variants = (
            {"shape": (8, 5120)},
            {"dtype": "fp32"},
            {"device": "cuda:0"},
        )
        for variant in bad_variants:
            with self.subTest(variant=variant):
                embedding, attention_output, mlp_output, attn_hc, ffn_hc, _, _ = self._build()
                attn_hc = _FakeMHCScratch(normalized=_FakeTensor(4, **variant))
                examples = self._build()[6]
                with self.assertRaises(ValueError):
                    alias_scratch_lifetime_slabs(
                        tokens=4,
                        hidden_size=5120,
                        examples=examples,
                        embedding=embedding,
                        attention_output=attention_output,
                        mlp_output=mlp_output,
                        attention_hc=attn_hc,
                        ffn_hc=ffn_hc,
                    )
                self.assertEqual(len(examples), 6)
        with self.assertRaises(TypeError):
            alias_scratch_lifetime_slabs(
                tokens=4,
                hidden_size=5120,
                examples=[],
                embedding=base[0],
                attention_output=base[1],
                mlp_output=base[2],
                attention_hc=base[3],
                ffn_hc=base[4],
            )

    def test_decoder_scratch_allocate_runs_alias_after_all_roles_before_return(self):
        tree = ast.parse(DECODER.read_text())
        scratch_cls = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Scratch"
        )
        allocate = next(
            node
            for node in scratch_cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "allocate"
        )
        calls = [
            node
            for node in ast.walk(allocate)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "alias_scratch_lifetime_slabs"
        ]
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(
            {kw.arg for kw in call.keywords},
            {
                "tokens",
                "hidden_size",
                "examples",
                "embedding",
                "attention_output",
                "mlp_output",
                "attention_hc",
                "ffn_hc",
            },
        )
        returns = [node for node in allocate.body if isinstance(node, ast.Return)]
        self.assertTrue(returns)
        # The alias call must run after router/routed/partial/mlp allocations and before return.
        alloc_lines = [
            node.lineno
            for node in allocate.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id in {"routed", "partial", "mlp_output"} for target in node.targets)
        ]
        self.assertLess(max(alloc_lines), call.lineno)
        self.assertLess(call.lineno, returns[-1].lineno)

        # Static guard: residual / engram_residual / MHC residual roles are not aliased.
        source = ast.get_source_segment(DECODER.read_text(), call)
        for protected in ("residual", "engram_residual"):
            self.assertNotIn(protected, source)
        for field in call.keywords:
            self.assertNotIn(field.arg, {"residual", "engram_residual"})


if __name__ == "__main__":
    unittest.main()

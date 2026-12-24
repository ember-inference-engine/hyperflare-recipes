# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs that prepare_call owners do not pin disposable scratch slabs.

b12x's PreparationSession._publish() copies every item in prepare_call()'s
PreparedCall.owners onto plan._prepared.owners for the lifetime of the plan
(past session.tune(), graph capture, and native-core export). Retaining any
disposable declaration view in prepare_call owners pins its entire backing
storage — in particular, retaining PreparedLseReduceScatter's `output`
(`scratch.attended[:mla_tokens]` on DeepSeek V4.1's attention/logits overlay)
pins the entire 794,296,320 B (757.50 MiB) `scratch.attention_logits_overlay.float32`
slab through export.
"""

import ast
import gc
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock
import weakref

REPO_ROOT = Path(__file__).resolve().parents[2]
HEAD_EXCHANGE = REPO_ROOT / "hyperflare_recipes" / "components" / "head_exchange.py"
MLA_NORM_QUANT = REPO_ROOT / "hyperflare_recipes" / "components" / "mla_norm_quant.py"
MOE = REPO_ROOT / "hyperflare_recipes" / "components" / "moe.py"
COLLECTIVES = REPO_ROOT / "hyperflare_recipes" / "components" / "collectives.py"
DECODER = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"


def _find_class(tree: ast.AST, name: str) -> ast.ClassDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name!r} not found")


def _owners_exprs_in(node: ast.AST, source: str) -> list[str]:
    results = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            for kw in sub.keywords:
                if kw.arg == "owners":
                    results.append(ast.get_source_segment(source, kw.value) or "")
    return results


def _names_in_expr(expr: str) -> set[str]:
    tree = ast.parse(expr, mode="eval")
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    return names


class _BackingSlab:
    """Simulated GPU untyped storage backing overlaid scratch views."""

    def __init__(self, nbytes: int) -> None:
        self.nbytes = nbytes


class _FakeTensor:
    """Minimal duck-typed tensor backed by a _BackingSlab for stdlib lifecycle tests."""

    def __init__(self, slab: _BackingSlab, shape: tuple[int, ...], dtype: object) -> None:
        self._slab = slab
        self.shape = tuple(shape)
        self.dtype = dtype

    def stride(self) -> tuple[int, ...]:
        s = 1
        out = []
        for dim in reversed(self.shape):
            out.append(s)
            s *= dim
        return tuple(reversed(out))


class _FakePrepared:
    def __init__(self, owners: tuple[object, ...]) -> None:
        self.owners = tuple(owners)


class _FakePlan:
    def __init__(self) -> None:
        self._prepared: _FakePrepared | None = None

    def request(self, *, name, prepare_call, collective=None):
        return SimpleNamespace(
            plan=self, name=name, prepare_call=prepare_call, collective=collective
        )

    def publish(self, owners: tuple[object, ...]) -> None:
        self._prepared = _FakePrepared(owners)


def _load_real_head_exchange_with_stubs(declared_requests: list):
    """Import production head_exchange.py with minimal stdlib-only stubs for torch/triton/b12x."""
    bf16 = object()
    fp32 = object()

    torch_mod = ModuleType("torch")
    torch_mod.bfloat16 = bf16
    torch_mod.float32 = fp32
    torch_mod.Tensor = _FakeTensor

    def _custom_op(*_a, **_kw):
        def _dec(fn):
            fn.register_fake = lambda f: f
            return fn
        return _dec

    torch_mod.library = SimpleNamespace(custom_op=_custom_op)
    torch_dist = ModuleType("torch.distributed")
    torch_dist.get_process_group_ranks = lambda group: tuple(group)
    torch_mod.distributed = torch_dist

    triton_mod = ModuleType("triton")
    triton_mod.jit = lambda fn: fn
    triton_lang = ModuleType("triton.language")
    triton_lang.constexpr = object
    triton_mod.language = triton_lang

    class _PreparedCall:
        def __init__(self, *, run, output=None, owners=()):
            self.run = run
            self.output = output
            self.owners = tuple(owners)

    b12x_mod = ModuleType("b12x")
    b12x_comm = ModuleType("b12x.comm")
    b12x_pcie = ModuleType("b12x.comm.pcie")
    b12x_pcie.query_from_runtime = lambda runtime, surface, call: (runtime, surface)
    b12x_pcie.plan = lambda query, runtime: _FakePlan()
    b12x_comm.pcie = b12x_pcie
    b12x_prep = ModuleType("b12x.preparation")
    b12x_prep.PreparedCall = _PreparedCall
    b12x_prep.CollectiveRequirement = lambda *, key, ranks: (key, ranks)
    b12x_mod.comm = b12x_comm
    b12x_mod.preparation = b12x_prep

    ign_mod = ModuleType("ignition")
    ign_prep = ModuleType("ignition.preparation")
    ign_tuning = ModuleType("ignition.preparation.tuning")
    ign_tuning.declare = lambda session, reqs, coordinator=None: declared_requests.extend(reqs)
    ign_prep.tuning = ign_tuning
    ign_mod.preparation = ign_prep

    hfr_mod = ModuleType("hyperflare_recipes")
    hfr_comp = ModuleType("hyperflare_recipes.components")
    hfr_coll = ModuleType("hyperflare_recipes.components.collectives")
    hfr_coll.PreparedAllGather = object
    hfr_coll._roce = lambda _rt: False
    hfr_comp.collectives = hfr_coll
    hfr_mod.components = hfr_comp

    stubs = {
        "torch": torch_mod,
        "torch.distributed": torch_dist,
        "triton": triton_mod,
        "triton.language": triton_lang,
        "b12x": b12x_mod,
        "b12x.comm": b12x_comm,
        "b12x.comm.pcie": b12x_pcie,
        "b12x.preparation": b12x_prep,
        "ignition": ign_mod,
        "ignition.preparation": ign_prep,
        "ignition.preparation.tuning": ign_tuning,
        "hyperflare_recipes": hfr_mod,
        "hyperflare_recipes.components": hfr_comp,
        "hyperflare_recipes.components.collectives": hfr_coll,
    }
    return stubs, bf16, fp32


class TestPrepareCallOwnersNoScratchLeak(unittest.TestCase):
    def test_prepared_lse_reduce_scatter_retains_only_runtime_in_owners(self):
        source = HEAD_EXCHANGE.read_text()
        cls = _find_class(ast.parse(source), "PreparedLseReduceScatter")
        owners = _owners_exprs_in(cls, source)
        self.assertEqual(owners, ["(runtime,)"])

    def test_prepared_mla_norm_quant_drops_disposable_owners_on_prepare_call(self):
        source = MLA_NORM_QUANT.read_text()
        cls = _find_class(ast.parse(source), "PreparedMLANormQuant")
        owners_exprs = _owners_exprs_in(cls, source)
        self.assertEqual(owners_exprs, ["call_owners", "call_owners"])

        assigns = [
            ast.get_source_segment(source, node.value) or ""
            for node in ast.walk(cls)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "call_owners" for t in node.targets)
        ]
        self.assertEqual(len(assigns), 2)
        for expr in assigns:
            parsed = ast.parse(expr, mode="eval").body
            self.assertIsInstance(parsed, ast.IfExp)
            self.assertEqual(ast.unparse(parsed.body), "()")
            bench_names = _names_in_expr(ast.unparse(parsed.orelse))
            self.assertIn("fixture", bench_names)
            self.assertIn("encoded", bench_names)

    def test_prepared_router_does_not_retain_logits_or_scratch_in_owners(self):
        source = MOE.read_text()
        cls = _find_class(ast.parse(source), "PreparedRouter")
        assigns = [
            ast.get_source_segment(source, node.value) or ""
            for node in ast.walk(cls)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "owners" for t in node.targets)
        ]
        self.assertEqual(len(assigns), 1)
        referenced = _names_in_expr(assigns[0])
        self.assertNotIn("logits", referenced)
        self.assertNotIn("scratch", referenced)
        self.assertIn("fused_ep_rank", referenced)

    def test_collectives_roce_and_varlen_do_not_retain_declaration_tensors(self):
        source = COLLECTIVES.read_text()
        tree = ast.parse(source)
        forbidden = {"source", "output", "counts"}
        for cls_name in ("PreparedReduceScatter", "PreparedGatherShards", "PreparedVarlenGather"):
            cls = _find_class(tree, cls_name)
            owners = _owners_exprs_in(cls, source)
            self.assertTrue(owners, f"expected owners= in {cls_name}")
            for expr in owners:
                if expr == "call.owners":
                    continue
                referenced = _names_in_expr(expr)
                self.assertEqual(
                    referenced & forbidden,
                    set(),
                    f"{cls_name} prepare_call owners={expr!r} retains disposable tensors",
                )

    def test_deepseek41_decoder_row_shard_quantizers_do_not_retain_src_or_enc(self):
        source = DECODER.read_text()
        tree = ast.parse(source)
        target_suffixes = {".attn_quant", ".ffn_quant"}
        found_sites: list[str] = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "request"
            ):
                name_kw = next((kw.value for kw in node.keywords if kw.arg == "name"), None)
                prep_kw = next((kw.value for kw in node.keywords if kw.arg == "prepare_call"), None)
                if (
                    isinstance(name_kw, ast.BinOp)
                    and isinstance(name_kw.right, ast.Constant)
                    and name_kw.right.value in target_suffixes
                ):
                    found_sites.append(name_kw.right.value)
                    self.assertIsNotNone(prep_kw, f"decoder.py:{node.lineno} missing prepare_call")
                    owners = _owners_exprs_in(prep_kw, source)
                    for expr in owners:
                        referenced = _names_in_expr(expr)
                        self.assertEqual(
                            referenced & {"src", "enc"},
                            set(),
                            f"decoder.py:{node.lineno} retains disposable src/enc in owners={expr!r}",
                        )
        # Exactly one .attn_quant site and two .ffn_quant sites (DMA + RoCE) exist in decoder.py.
        self.assertEqual(sorted(found_sites), [".attn_quant", ".ffn_quant", ".ffn_quant"])

    def test_real_prepared_lse_reduce_scatter_releases_overlay_slab_after_publish(self):
        """Instantiate production PreparedLseReduceScatter and prove the 757.5 MiB overlay slab GCs."""
        declared: list = []
        stubs, bf16, fp32 = _load_real_head_exchange_with_stubs(declared)
        mod_name = "_head_exchange_real_owners_test"
        with mock.patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location(mod_name, HEAD_EXCHANGE)
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            try:
                spec.loader.exec_module(module)
                runtime = SimpleNamespace(
                    total_heads=64,
                    heads_per_rank=16,
                    head_dim=512,
                    max_batch_size=32,
                    exchange_group=(0, 1, 2, 3),
                )
                overlay_slab = _BackingSlab(1536 * 129280 * 4)  # 794,296,320 B (757.50 MiB)
                partial_slab = _BackingSlab(16 * 64 * 512 * 2)
                lse_slab = _BackingSlab(16 * 64 * 4)
                slab_ref = weakref.ref(overlay_slab)
                partial_ref = weakref.ref(partial_slab)
                lse_ref = weakref.ref(lse_slab)

                scratch_examples = {
                    "scratch.attention_logits_overlay.float32": overlay_slab,
                    "scratch.local_logits": _FakeTensor(overlay_slab, (1536, 129280), fp32),
                    "attn.attended": _FakeTensor(overlay_slab, (16, 16, 512), bf16),
                }
                partial = _FakeTensor(partial_slab, (16, 64, 512), bf16)
                lse = _FakeTensor(lse_slab, (16, 64), fp32)
                attended_view = scratch_examples["attn.attended"]

                op = module.PreparedLseReduceScatter(
                    partial,
                    lse,
                    attended_view,
                    runtime=runtime,
                    session=object(),
                    coordinator=object(),
                    name="layer2.attention.dcp_lse_combine",
                )
                op.functional(session=object())
                self.assertEqual(len(declared), 1)
                req = declared[0]
                call = req.prepare_call(SimpleNamespace(run=lambda **_kw: None))
                # Mirror b12x/preparation/session.py:3719 (_publish).
                req.plan.publish(call.owners)
                plan = op.plan

                # Mirror bootstrap.py clearing scratch_examples & session.tune() clearing requests.
                del overlay_slab, partial_slab, lse_slab, partial, lse, attended_view, req, call
                scratch_examples.clear()
                declared.clear()
                gc.collect()

                self.assertIsNone(slab_ref(), "757.5 MiB overlay slab must GC after _publish()")
                self.assertIsNone(partial_ref(), "dcp_decode.attended_full must GC after _publish()")
                self.assertIsNone(lse_ref(), "dcp_decode.lse_full must GC after _publish()")
                self.assertEqual(plan._prepared.owners, (runtime,))
            finally:
                sys.modules.pop(mod_name, None)


if __name__ == "__main__":
    unittest.main()

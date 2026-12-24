# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only contract tests for DP-EP two-strip prefill overlap (--dp-ep-prefill-tbo).

Runs with Python stdlib only (no CUDA or PyTorch required) and verifies:
1. `_choose_ep_strip_tokens` default invariance and `tbo_two_strip=True` splitting.
2. `_run_dp_ep_ffn_tbo` execution order against a strict single-channel round-owner
   mock (proving `start_dispatch -> finish_dispatch -> start_combine -> finish_combine`
   never overlaps two rounds on the single `PCIeEpAllToAll` instance, overlaps
   `shared(i)` with `start_dispatch(i)` and `route(i + 1)` with `start_combine(i)`,
   and produces exact numerical equivalence with single-strip `_run_dp_ep_ffn`).
3. `PreparedEpAllToAll` async combine ops (`flare::ep_combine_start`,
   `flare::ep_combine_wait`), event isolation, buffer materialization/barriers,
   and `DeepSeek41Parameters` / `bootstrap.py` default-OFF invariance.
"""

from __future__ import annotations

import ast
import pathlib
import types
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PKG = REPO_ROOT / "hyperflare_recipes"


def _load_decoder_functions(*names: str, extra_globals: dict | None = None) -> dict:
    src = (PKG / "recipes/deepseek41/decoder.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="decoder.py")
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id.startswith("_DP_EP_"):
                    selected.append(node)
                    break
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "PreparedLayer":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in names:
                    selected.append(item)
    ns: dict = {}
    if "_dp_ep_tbo_strip_plan" in names:
        config_src = (PKG / "recipes/deepseek41/config.py").read_text(encoding="utf-8")
        for node in ast.parse(config_src, filename="config.py").body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                target = node.targets[0] if isinstance(node, ast.Assign) else node.target
                if isinstance(target, ast.Name) and target.id == "DP_EP_VERIFY_TBO_MIN_TOKENS":
                    ns[target.id] = ast.literal_eval(node.value)
                    break
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(ast.Module(body=selected, type_ignores=[]), "decoder.py", "exec"), ns)
    return ns


class _FakeTensor:
    """Minimal 2D list-backed tensor supporting slicing, shape, and pad/cat."""

    def __init__(self, rows: list[list[float]]):
        self.rows = [list(r) for r in rows]

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), len(self.rows[0]) if self.rows else 0)

    @property
    def ndim(self) -> int:
        return 2

    def __getitem__(self, sl):
        if isinstance(sl, slice):
            return _FakeTensor(self.rows[sl])
        return self.rows[sl]

    def __eq__(self, other) -> bool:
        return isinstance(other, _FakeTensor) and self.rows == other.rows


class _FakeTorch:
    int32 = int

    class nn:
        class functional:
            @staticmethod
            def pad(t: _FakeTensor, pad_spec, value=0):
                pad_rows = pad_spec[3] if len(pad_spec) == 4 else pad_spec[1]
                cols = t.shape[1]
                return _FakeTensor(t.rows + [[value] * cols for _ in range(pad_rows)])

    @staticmethod
    def cat(tensors, dim=0):
        assert dim == 0
        out = []
        for t in tensors:
            out.extend(t.rows)
        return _FakeTensor(out)


class _StrictSingleChannelEpA2A:
    """Enforces PCIeEpAllToAll's single-instance sequential round-owner contract."""

    def __init__(self, trace: list[str]):
        self.trace = trace
        self.state = "idle"
        self.round_idx = 0
        self.ep_valid_tokens = None

    def start_dispatch(self, source, topk_ids, topk_weights, *, live_local=None, dependencies=()):
        if self.state != "idle":
            raise RuntimeError(f"round-owner violation: start_dispatch while state={self.state}")
        self.state = "dispatch_pending"
        self.trace.append(f"start_dispatch:{self.round_idx}")
        return (self.round_idx, source, topk_ids, topk_weights, live_local)

    def finish_dispatch(self, pending, *, dependencies=()):
        if self.state != "dispatch_pending":
            raise RuntimeError(f"round-owner violation: finish_dispatch while state={self.state}")
        idx, source, topk_ids, topk_weights, _ = pending
        self.state = "dispatched"
        self.trace.append(f"finish_dispatch:{idx}")
        return (source, None, topk_ids, topk_weights)

    def start_combine(self, ep_out, *, addend=None, live_local=None, dependencies=()):
        if self.state != "dispatched":
            raise RuntimeError(f"round-owner violation: start_combine while state={self.state}")
        self.state = "combine_pending"
        self.trace.append(f"start_combine:{self.round_idx}")
        return (self.round_idx, ep_out, addend, live_local)

    def finish_combine(self, pending, *, dependencies=()):
        if self.state != "combine_pending":
            raise RuntimeError(f"round-owner violation: finish_combine while state={self.state}")
        idx, ep_out, addend, _ = pending
        self.state = "idle"
        self.round_idx += 1
        self.trace.append(f"finish_combine:{idx}")
        combined = [
            [a + b for a, b in zip(r_e, r_s)]
            for r_e, r_s in zip(ep_out.rows, addend.rows)
        ]
        return _FakeTensor(combined)

    def combine(self, ep_out, *, addend=None, live_local=None):
        pending = self.start_combine(ep_out, addend=addend, live_local=live_local)
        return self.finish_combine(pending)


class TestDpEpPrefillTboStatic(unittest.TestCase):
    def test_choose_ep_strip_tokens_default_and_tbo_splitting(self):
        ns = _load_decoder_functions("_choose_ep_strip_tokens")
        choose = ns["_choose_ep_strip_tokens"]

        # Default (tbo_two_strip=False) preserves single-strip up to ep_cap.
        self.assertEqual(choose(4096, 4096), 4096)
        self.assertEqual(choose(2048, 4096), 2048)
        self.assertEqual(choose(1024, 4096), 1024)
        self.assertEqual(choose(8192, 4096), 4096)

        # Opt-in prefill tbo_two_strip=True enforces >=2 equal strips for even T >= 1024.
        self.assertEqual(choose(4096, 4096, tbo_two_strip=True), 2048)
        self.assertEqual(choose(2048, 4096, tbo_two_strip=True), 1024)
        self.assertEqual(choose(1024, 4096, tbo_two_strip=True), 512)
        # Small chunks (< 1024) and odd sizes stay single-strip for prefill TBO.
        self.assertEqual(choose(512, 4096, tbo_two_strip=True), 512)
        self.assertEqual(choose(256, 4096, tbo_two_strip=True), 256)
        self.assertEqual(choose(1025, 4096, tbo_two_strip=True), 1025)
        # Respects tighter ep_cap when ep_cap < tokens // 2.
        self.assertEqual(choose(4096, 1024, tbo_two_strip=True), 1024)

        # Opt-in verify TBO (tbo_min_tokens=627, tbo_allow_odd=True) covers all large
        # packed-verify shapes (627, 768, 1024, 1536) while keeping <= 512 single-strip.
        self.assertEqual(choose(1536, 4096, tbo_two_strip=True, tbo_min_tokens=627, tbo_allow_odd=True), 768)
        self.assertEqual(choose(1024, 4096, tbo_two_strip=True, tbo_min_tokens=627, tbo_allow_odd=True), 512)
        self.assertEqual(choose(768, 4096, tbo_two_strip=True, tbo_min_tokens=627, tbo_allow_odd=True), 384)
        self.assertEqual(choose(627, 4096, tbo_two_strip=True, tbo_min_tokens=627, tbo_allow_odd=True), 314)
        self.assertEqual(choose(512, 4096, tbo_two_strip=True, tbo_min_tokens=627, tbo_allow_odd=True), 512)
        self.assertEqual(choose(384, 4096, tbo_two_strip=True, tbo_min_tokens=627, tbo_allow_odd=True), 384)

    def test_prepared_layer_tbo_mode_eligibility_verify_decode_prefill_draft(self):
        ns = _load_decoder_functions("_choose_ep_strip_tokens", "_dp_ep_tbo_strip_plan")
        plan = ns["_dp_ep_tbo_strip_plan"]

        # Packed-verify targets are constructed with mode="verify" (width > 1) and must
        # activate 2-strip TBO for all T >= 627 while keeping <= 512 single-strip.
        for tokens, exp_strip in ((627, 314), (768, 384), (1024, 512), (1536, 768)):
            self.assertEqual(
                plan("verify", tokens, 4096, dp_ep_prefill_tbo=False, dp_ep_verify_tbo=True, overlap_enabled=True),
                (exp_strip, 2, True),
            )
            self.assertEqual(
                plan("decode", tokens, 4096, dp_ep_prefill_tbo=False, dp_ep_verify_tbo=True, overlap_enabled=True),
                (exp_strip, 2, True),
            )
            # Default OFF and --no-stream-overlap keep 1 strip.
            self.assertEqual(
                plan("verify", tokens, 4096, dp_ep_prefill_tbo=False, dp_ep_verify_tbo=False, overlap_enabled=True),
                (tokens, 1, False),
            )
            self.assertEqual(
                plan("verify", tokens, 4096, dp_ep_prefill_tbo=False, dp_ep_verify_tbo=True, overlap_enabled=False),
                (tokens, 1, False),
            )

        for small_tokens in (1, 128, 384, 512):
            self.assertEqual(
                plan("verify", small_tokens, 4096, dp_ep_prefill_tbo=True, dp_ep_verify_tbo=True, overlap_enabled=True),
                (small_tokens, 1, False),
            )

        # Draft mode must never activate verify or prefill TBO.
        self.assertEqual(
            plan("draft", 1024, 4096, dp_ep_prefill_tbo=True, dp_ep_verify_tbo=True, overlap_enabled=True),
            (1024, 1, False),
        )
        # Prefill mode is gated exclusively by dp_ep_prefill_tbo (even T >= 1024), not dp_ep_verify_tbo.
        self.assertEqual(
            plan("prefill", 1024, 4096, dp_ep_prefill_tbo=False, dp_ep_verify_tbo=True, overlap_enabled=True),
            (1024, 1, False),
        )
        self.assertEqual(
            plan("prefill", 4096, 4096, dp_ep_prefill_tbo=True, dp_ep_verify_tbo=False, overlap_enabled=True),
            (2048, 2, True),
        )
        self.assertEqual(
            plan("prefill", 1025, 4096, dp_ep_prefill_tbo=True, dp_ep_verify_tbo=True, overlap_enabled=True),
            (1025, 1, False),
        )

    def test_verify_tbo_odd_padded_tail_strip_and_live_local_equivalence(self):
        class _FakeLiveScalar:
            def __init__(self, value: int):
                self.value = int(value)

            def __sub__(self, other: int):
                return _FakeLiveScalar(self.value - int(other))

            def clamp(self, lo: int, hi: int):
                return _FakeLiveScalar(max(int(lo), min(int(hi), self.value)))

            def to(self, _dtype):
                return _FakeLiveScalar(self.value)

        ns = _load_decoder_functions(
            "_run_dp_ep_ffn",
            "_slice_dp_ep_tbo_strip",
            "_run_dp_ep_ffn_tbo",
            extra_globals={"torch": _FakeTorch},
        )

        def make_layer(trace: list[str], num_strips: int, strip_tokens: int, *, expect_valid_tokens: bool):
            layer = types.SimpleNamespace()
            layer.ep_num_strips = num_strips
            layer.ep_strip_tokens = strip_tokens
            layer.ep_a2a = _StrictSingleChannelEpA2A(trace)
            if num_strips > 1:
                layer.ep_tail_live = _FakeLiveScalar(7 - strip_tokens)

            def router_projection(x: _FakeTensor):
                return _FakeTensor([[v * 0.5 for v in row] for row in x.rows])

            def router(logits: _FakeTensor, image_mask=None, num_valid_tokens=None):
                # Enforce PreparedRouter.runtime_options() contract strictly.
                if expect_valid_tokens and num_valid_tokens is None:
                    raise ValueError("functional router requires num_valid_tokens")
                if not expect_valid_tokens and num_valid_tokens is not None:
                    raise ValueError("router was prepared without num_valid_tokens")
                n_valid = logits.shape[0] if num_valid_tokens is None else num_valid_tokens.value
                trace.append(f"router_valid:{n_valid}/{logits.shape[0]}")
                ids = _FakeTensor([
                    [int(row[0]) % 4 if idx < n_valid else 0]
                    for idx, row in enumerate(logits.rows)
                ])
                weights = _FakeTensor([
                    [1.0 + row[0] if idx < n_valid else 0.0]
                    for idx, row in enumerate(logits.rows)
                ])
                return types.SimpleNamespace(ids=ids, weights=weights)

            def shared(x: _FakeTensor, live_tokens=None):
                n_valid = x.shape[0] if live_tokens is None else live_tokens.value
                return _FakeTensor([
                    [v * 2.0 + 1.0 for v in row] if idx < n_valid else [0.0] * len(row)
                    for idx, row in enumerate(x.rows)
                ])

            shared.accepts_live_tokens = True

            def experts(vals: _FakeTensor, ids: _FakeTensor, weights: _FakeTensor, a_scales=None, **kw):
                return _FakeTensor([
                    [v * w[0] + float(i[0]) for v in row]
                    for row, i, w in zip(vals.rows, ids.rows, weights.rows)
                ])

            layer.router_projection = router_projection
            layer.router = router
            layer.shared = shared
            layer.experts = experts
            layer._slice_dp_ep_tbo_strip = types.MethodType(ns["_slice_dp_ep_tbo_strip"], layer)
            layer._run_dp_ep_ffn = types.MethodType(ns["_run_dp_ep_ffn"], layer)
            layer._run_dp_ep_ffn_tbo = types.MethodType(ns["_run_dp_ep_ffn_tbo"], layer)
            return layer

        # Odd packed-verify shape (7 tokens -> strip 0: 4 rows, strip 1: 3 live rows + 1 pad row),
        # exercising live_local across empty, strip-0-only, boundary, partial-tail, and full cases,
        # plus the static-shape (live_local=None, ep_tail_live=3) path.
        norm = _FakeTensor([[float(r + 1 + c) for c in range(4)] for r in range(7)])
        for live_count in (0, 2, 4, 5, 7):
            ref_trace: list[str] = []
            tbo_trace: list[str] = []
            live = _FakeLiveScalar(live_count)

            ref_layer = make_layer(ref_trace, num_strips=1, strip_tokens=7, expect_valid_tokens=True)
            ref_route = ref_layer.router(ref_layer.router_projection(norm), num_valid_tokens=live)
            ref_out = ref_layer._run_dp_ep_ffn(norm, ref_route.ids, ref_route.weights, live_local=live)

            tbo_layer = make_layer(tbo_trace, num_strips=2, strip_tokens=4, expect_valid_tokens=True)
            tbo_out = tbo_layer._run_dp_ep_ffn_tbo(norm, live_local=live)

            self.assertEqual(tbo_out.shape, (7, 4))
            self.assertEqual(tbo_out, ref_out, f"mismatch for odd tail strip with live_count={live_count}")
            self.assertEqual(tbo_layer.ep_a2a.state, "idle")
            self.assertIn(f"router_valid:{min(live_count, 4)}/4", tbo_trace)
            self.assertIn(f"router_valid:{max(0, min(live_count - 4, 3))}/4", tbo_trace)

        # Static-shape odd tail strip (live_local=None): router must NOT receive num_valid_tokens,
        # while ep_tail_live still bounds dispatch/combine on the padded tail strip.
        ref_static_trace: list[str] = []
        tbo_static_trace: list[str] = []
        ref_static = make_layer(ref_static_trace, num_strips=1, strip_tokens=7, expect_valid_tokens=False)
        ref_static_route = ref_static.router(ref_static.router_projection(norm))
        ref_static_out = ref_static._run_dp_ep_ffn(norm, ref_static_route.ids, ref_static_route.weights)

        tbo_static = make_layer(tbo_static_trace, num_strips=2, strip_tokens=4, expect_valid_tokens=False)
        tbo_static_out = tbo_static._run_dp_ep_ffn_tbo(norm, live_local=None)
        self.assertEqual(tbo_static_out.shape, (7, 4))
        self.assertEqual(tbo_static_out, ref_static_out)
        self.assertEqual(tbo_static.ep_a2a.state, "idle")

    def test_tbo_two_strip_ordering_round_owner_and_exact_equivalence(self):
        ns = _load_decoder_functions(
            "_run_dp_ep_ffn",
            "_slice_dp_ep_tbo_strip",
            "_run_dp_ep_ffn_tbo",
            extra_globals={"torch": _FakeTorch},
        )
        tbo_trace: list[str] = []
        ref_trace: list[str] = []

        def make_layer(trace: list[str], num_strips: int, strip_tokens: int):
            layer = types.SimpleNamespace()
            layer.ep_num_strips = num_strips
            layer.ep_strip_tokens = strip_tokens
            layer.ep_a2a = _StrictSingleChannelEpA2A(trace)

            def router_projection(x: _FakeTensor):
                trace.append(f"router_proj:{x.shape[0]}")
                return _FakeTensor([[v * 0.5 for v in row] for row in x.rows])

            def router(logits: _FakeTensor, image_mask=None, num_valid_tokens=None):
                trace.append(f"router:{logits.shape[0]}")
                ids = _FakeTensor([[int(row[0]) % 4] for row in logits.rows])
                weights = _FakeTensor([[1.0 + row[0]] for row in logits.rows])
                return types.SimpleNamespace(ids=ids, weights=weights)

            def shared(x: _FakeTensor):
                trace.append(f"shared:{x.shape[0]}")
                return _FakeTensor([[v * 2.0 + 1.0 for v in row] for row in x.rows])

            def experts(vals: _FakeTensor, ids: _FakeTensor, weights: _FakeTensor, a_scales=None, **kw):
                trace.append(f"experts:{vals.shape[0]}")
                return _FakeTensor([
                    [v * w[0] + float(i[0]) for v in row]
                    for row, i, w in zip(vals.rows, ids.rows, weights.rows)
                ])

            layer.router_projection = router_projection
            layer.router = router
            layer.shared = shared
            layer.experts = experts
            layer._slice_dp_ep_tbo_strip = types.MethodType(ns["_slice_dp_ep_tbo_strip"], layer)
            layer._run_dp_ep_ffn = types.MethodType(ns["_run_dp_ep_ffn"], layer)
            layer._run_dp_ep_ffn_tbo = types.MethodType(ns["_run_dp_ep_ffn_tbo"], layer)
            return layer

        norm = _FakeTensor([[float(r + c) for c in range(4)] for r in range(8)])

        # Reference single-strip execution (1 x 8).
        ref_layer = make_layer(ref_trace, num_strips=1, strip_tokens=8)
        ref_route = ref_layer.router(ref_layer.router_projection(norm))
        ref_out = ref_layer._run_dp_ep_ffn(norm, ref_route.ids, ref_route.weights)

        # Two-strip TBO execution (2 x 4).
        tbo_layer = make_layer(tbo_trace, num_strips=2, strip_tokens=4)
        tbo_out = tbo_layer._run_dp_ep_ffn_tbo(norm)

        # Exact numerical equivalence across all rows and columns.
        self.assertEqual(tbo_out, ref_out)
        # Strict single-channel sequential round ownership + intended overlap windows:
        #   route(0) -> start_dispatch(0) || shared(0) -> finish_dispatch(0) -> experts(0)
        #   -> start_combine(0) || route(1) -> finish_combine(0)
        #   -> start_dispatch(1) || shared(1) -> finish_dispatch(1) -> experts(1)
        #   -> start_combine(1) -> finish_combine(1)
        self.assertEqual(
            tbo_trace,
            [
                "router_proj:4",
                "router:4",
                "start_dispatch:0",
                "shared:4",
                "finish_dispatch:0",
                "experts:4",
                "start_combine:0",
                "router_proj:4",
                "router:4",
                "finish_combine:0",
                "start_dispatch:1",
                "shared:4",
                "finish_dispatch:1",
                "experts:4",
                "start_combine:1",
                "finish_combine:1",
            ],
        )
        self.assertEqual(tbo_layer.ep_a2a.state, "idle")

    def test_collectives_async_combine_contract_and_barriers(self):
        src = (PKG / "components/collectives.py").read_text(encoding="utf-8")
        self.assertIn('@torch.library.custom_op("flare::ep_combine_start"', src)
        self.assertIn('@torch.library.custom_op("flare::ep_combine_wait"', src)
        self.assertIn("def start_combine(", src)
        self.assertIn("def finish_combine(", src)
        self.assertIn("def supports_async_combine(", src)
        self.assertIn("self.combine_handoff_ev = StreamEventSlot()", src)
        self.assertIn("self.combine_done_ev = StreamEventSlot()", src)
        self.assertIn("ep_out = _materialize_async_input(ep_out)", src)
        self.assertIn("order_barrier(ep_out, [self._token])", src)

    def test_recipe_and_bootstrap_default_off_invariance_and_single_strip_cap(self):
        recipe_src = (PKG / "recipes/deepseek41/recipe.py").read_text(encoding="utf-8")
        self.assertIn('flag="--dp-ep-prefill-tbo"', recipe_src)
        self.assertIn('flag="--dp-ep-verify-tbo"', recipe_src)
        self.assertIn('("dp_ep_prefill_tbo", "--dp-ep-prefill-tbo", False)', recipe_src)
        self.assertIn('("dp_ep_verify_tbo", "--dp-ep-verify-tbo", False)', recipe_src)
        self.assertIn("if self.dp_ep_prefill_tbo:", recipe_src)
        self.assertIn("if self.dp_ep_verify_tbo:", recipe_src)
        self.assertIn("def effective_ep_slab_max_local_tokens(", recipe_src)

        boot_src = (PKG / "recipes/deepseek41/bootstrap.py").read_text(encoding="utf-8")
        self.assertIn("if config.dp_ep_prefill_tbo:", boot_src)
        self.assertIn('tuning_payload["dp_ep_prefill_tbo"] = True', boot_src)
        self.assertIn("if config.dp_ep_verify_tbo:", boot_src)
        self.assertIn('tuning_payload["dp_ep_verify_tbo"] = True', boot_src)
        self.assertIn("ep_slab_max_local = config.ep_slab_max_local_tokens", boot_src)
        self.assertIn("max_local_tokens=ep_slab_max_local", boot_src)

        dec_src = (PKG / "recipes/deepseek41/decoder.py").read_text(encoding="utf-8")
        self.assertIn("_DP_EP_TBO_RESERVE_SMS = 8", dec_src)
        self.assertIn("def _resolve_dp_ep_layer_codecs(", dec_src)
        self.assertIn("def _run_dp_ep_ffn_tbo_dual_channel(", dec_src)
        self.assertIn("min(ep_hetero_recv_tokens, shard.world_size * strip_runtime_cap)", dec_src)

        qual_src = (PKG.parent / "qualify/deepseek41_dp_ep.py").read_text(encoding="utf-8")
        self.assertIn('"--dp-ep-verify-tbo"', qual_src)
        self.assertIn('"--no-dp-ep-verify-tbo"', qual_src)
        self.assertIn('"--prefill-ep-dispatch-codec"', qual_src)
        self.assertIn('"--prefill-ep-combine-codec"', qual_src)
        self.assertIn('("mxfp4", "bf16")', qual_src)
        self.assertIn('("mxfp4", "mxfp8")', qual_src)

        # Extract and directly execute `effective_ep_max_local_tokens` clamping logic across
        # all four (prefill_tbo, verify_tbo) flag combinations.
        tree = ast.parse(recipe_src, filename="recipe.py")
        clamp_fn = None
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "DeepSeek41Parameters":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "effective_ep_max_local_tokens":
                        clamp_fn = item
        self.assertIsNotNone(clamp_fn)
        ns: dict = {}
        exec(compile(ast.Module(body=[clamp_fn], type_ignores=[]), "recipe.py", "exec"), ns)
        fn = ns["effective_ep_max_local_tokens"]
        for prefill_tbo, verify_tbo, overlap, floor, envelopes, expected in (
            (False, False, True, 627, (4096, 1536, 0), 4096),
            (True, False, True, 627, (4096, 1536, 0), 1023),
            (False, True, True, 627, (4096, 1536, 0), 626),
            (True, True, True, 627, (4096, 1536, 0), 626),
            (False, True, True, 192, (4096, 1536, 0), 191),
            (True, True, True, 78, (4096, 1536, 0), 77),
            (True, True, False, 192, (4096, 1536, 0), 4096),
            (True, False, True, 627, (512, 1536, 0), 4096),
            (False, True, True, 627, (4096, 512, 0), 4096),
            (True, True, True, 627, (1025, 1536, 0), 626),
        ):
            stub = types.SimpleNamespace(
                dp_ep_prefill_tbo=prefill_tbo,
                dp_ep_verify_tbo=verify_tbo,
                dp_ep_verify_tbo_min_tokens=floor,
                stream_overlap=types.SimpleNamespace(enabled=overlap),
                _ep_token_envelopes=lambda _w, e=envelopes: e,
                effective_ep_slab_max_local_tokens=lambda _w: 4096,
            )
            self.assertEqual(fn(stub, 4), expected)

    def test_dual_channel_tbo_overlap_ordering_round_owners_and_exact_equivalence(self):
        class _StrictLabeledEpA2A(_StrictSingleChannelEpA2A):
            supports_async_combine = True

            def __init__(self, label: str, trace: list[str]):
                super().__init__(trace)
                self.label = label
                self._token = f"tok_{label}"

            def start_dispatch(self, source, topk_ids, topk_weights, *, live_local=None, dependencies=()):
                if self.state != "idle":
                    raise RuntimeError(f"{self.label} round-owner violation: start_dispatch while {self.state}")
                self.state = "dispatch_pending"
                self.trace.append(f"{self.label}.start_dispatch:{self.round_idx}")
                return (self.round_idx, source, topk_ids, topk_weights, live_local)

            def finish_dispatch(self, pending, *, dependencies=()):
                if self.state != "dispatch_pending":
                    raise RuntimeError(f"{self.label} round-owner violation: finish_dispatch while {self.state}")
                idx, source, topk_ids, topk_weights, _ = pending
                self.state = "dispatched"
                self.trace.append(f"{self.label}.finish_dispatch:{idx}")
                return (source, None, topk_ids, topk_weights)

            def start_combine(self, ep_out, *, addend=None, live_local=None, dependencies=()):
                if self.state != "dispatched":
                    raise RuntimeError(f"{self.label} round-owner violation: start_combine while {self.state}")
                self.state = "combine_pending"
                self.trace.append(f"{self.label}.start_combine:{self.round_idx}")
                return (self.round_idx, ep_out, addend, live_local)

            def finish_combine(self, pending, *, dependencies=()):
                if self.state != "combine_pending":
                    raise RuntimeError(f"{self.label} round-owner violation: finish_combine while {self.state}")
                idx, ep_out, addend, _ = pending
                self.state = "idle"
                self.round_idx += 1
                self.trace.append(f"{self.label}.finish_combine:{idx}")
                combined = [
                    [a + b for a, b in zip(r_e, r_s)]
                    for r_e, r_s in zip(ep_out.rows, addend.rows)
                ]
                return _FakeTensor(combined)

        ns = _load_decoder_functions(
            "_run_dp_ep_ffn",
            "_slice_dp_ep_tbo_strip",
            "_run_dp_ep_ffn_tbo_dual_channel",
            "_run_dp_ep_ffn_tbo",
            extra_globals={"torch": _FakeTorch},
        )

        def make_layer(trace: list[str], num_strips: int, strip_tokens: int, *, dual: bool, tail_live=None):
            layer = types.SimpleNamespace()
            layer.ep_num_strips = num_strips
            layer.ep_strip_tokens = strip_tokens
            layer.ep_a2a = _StrictLabeledEpA2A("ch0", trace) if dual else _StrictSingleChannelEpA2A(trace)
            layer.ep_a2a_alt = _StrictLabeledEpA2A("ch1", trace) if dual else None
            if tail_live is not None:
                layer.ep_tail_live = tail_live

            def router_projection(x: _FakeTensor):
                trace.append(f"router_proj:{x.shape[0]}")
                return _FakeTensor([[v * 0.5 for v in row] for row in x.rows])

            def router(logits: _FakeTensor, image_mask=None, num_valid_tokens=None):
                n_valid = logits.shape[0] if num_valid_tokens is None else num_valid_tokens.value
                trace.append(f"router:{n_valid}/{logits.shape[0]}")
                ids = _FakeTensor([
                    [int(row[0]) % 4 if idx < n_valid else 0]
                    for idx, row in enumerate(logits.rows)
                ])
                weights = _FakeTensor([
                    [1.0 + row[0] if idx < n_valid else 0.0]
                    for idx, row in enumerate(logits.rows)
                ])
                return types.SimpleNamespace(ids=ids, weights=weights)

            def shared(x: _FakeTensor, live_tokens=None):
                n_valid = x.shape[0] if live_tokens is None else live_tokens.value
                trace.append(f"shared:{n_valid}/{x.shape[0]}")
                return _FakeTensor([
                    [v * 2.0 + 1.0 for v in row] if idx < n_valid else [0.0] * len(row)
                    for idx, row in enumerate(x.rows)
                ])

            shared.accepts_live_tokens = True

            def experts(vals: _FakeTensor, ids: _FakeTensor, weights: _FakeTensor, a_scales=None, **kw):
                trace.append(f"experts:{vals.shape[0]}")
                return _FakeTensor([
                    [v * w[0] + float(i[0]) for v in row]
                    for row, i, w in zip(vals.rows, ids.rows, weights.rows)
                ])

            layer.router_projection = router_projection
            layer.router = router
            layer.shared = shared
            layer.experts = experts
            layer._slice_dp_ep_tbo_strip = types.MethodType(ns["_slice_dp_ep_tbo_strip"], layer)
            layer._run_dp_ep_ffn = types.MethodType(ns["_run_dp_ep_ffn"], layer)
            layer._run_dp_ep_ffn_tbo_dual_channel = types.MethodType(ns["_run_dp_ep_ffn_tbo_dual_channel"], layer)
            layer._run_dp_ep_ffn_tbo = types.MethodType(ns["_run_dp_ep_ffn_tbo"], layer)
            return layer

        norm = _FakeTensor([[float(r + c) for c in range(4)] for r in range(8)])
        ref_trace: list[str] = []
        ref_layer = make_layer(ref_trace, num_strips=1, strip_tokens=8, dual=False)
        ref_route = ref_layer.router(ref_layer.router_projection(norm))
        ref_out = ref_layer._run_dp_ep_ffn(norm, ref_route.ids, ref_route.weights)

        dual_trace: list[str] = []
        dual_layer = make_layer(dual_trace, num_strips=2, strip_tokens=4, dual=True)
        dual_out = dual_layer._run_dp_ep_ffn_tbo(norm)
        self.assertEqual(dual_out, ref_out)
        self.assertEqual(dual_layer.ep_a2a.state, "idle")
        self.assertEqual(dual_layer.ep_a2a_alt.state, "idle")
        self.assertEqual(
            dual_trace,
            [
                "router_proj:4",
                "router:4/4",
                "ch0.start_dispatch:0",
                "router_proj:4",
                "router:4/4",
                "ch1.start_dispatch:0",
                "shared:4/4",
                "ch0.finish_dispatch:0",
                "experts:4",
                "ch0.start_combine:0",
                "shared:4/4",
                "ch1.finish_dispatch:0",
                "experts:4",
                "ch1.start_combine:0",
                "ch0.finish_combine:0",
                "ch1.finish_combine:0",
            ],
        )

        # Odd padded tail strip (7 = 4 + 3+1pad) across all live_local boundary counts + static None.
        class _FakeLiveScalar:
            def __init__(self, value: int):
                self.value = int(value)

            def __sub__(self, other: int):
                return _FakeLiveScalar(self.value - int(other))

            def clamp(self, lo: int, hi: int):
                return _FakeLiveScalar(max(int(lo), min(int(hi), self.value)))

            def to(self, _dtype):
                return _FakeLiveScalar(self.value)

        norm7 = _FakeTensor([[float(r + 1 + c) for c in range(4)] for r in range(7)])
        for live_count in (0, 2, 4, 5, 7):
            live = _FakeLiveScalar(live_count)
            r_layer = make_layer([], num_strips=1, strip_tokens=7, dual=False)
            r_route = r_layer.router(r_layer.router_projection(norm7), num_valid_tokens=live)
            r_out = r_layer._run_dp_ep_ffn(norm7, r_route.ids, r_route.weights, live_local=live)

            d_layer = make_layer([], num_strips=2, strip_tokens=4, dual=True, tail_live=_FakeLiveScalar(3))
            d_out = d_layer._run_dp_ep_ffn_tbo(norm7, live_local=live)
            self.assertEqual(d_out, r_out, f"dual-channel mismatch for odd tail live_count={live_count}")
            self.assertEqual(d_layer.ep_a2a.state, "idle")
            self.assertEqual(d_layer.ep_a2a_alt.state, "idle")

        r_static = make_layer([], num_strips=1, strip_tokens=7, dual=False)
        r_static_route = r_static.router(r_static.router_projection(norm7))
        r_static_out = r_static._run_dp_ep_ffn(norm7, r_static_route.ids, r_static_route.weights)
        d_static = make_layer([], num_strips=2, strip_tokens=4, dual=True, tail_live=_FakeLiveScalar(3))
        self.assertEqual(d_static._run_dp_ep_ffn_tbo(norm7, live_local=None), r_static_out)

    def test_resolve_dp_ep_layer_codecs_collective_class_and_strip_isolation(self):
        ns = _load_decoder_functions("_resolve_dp_ep_layer_codecs")
        resolve = ns["_resolve_dp_ep_layer_codecs"]
        base0, base1 = object(), object()
        pref0, pref1 = object(), object()

        # EncoderOnly prefill ALWAYS uses the prefill codec alias (1-strip and 2-strip).
        for strips in (1, 2):
            self.assertEqual(
                resolve(
                    mode="prefill",
                    encoder_only=True,
                    ep_num_strips=strips,
                    ep_runtime=base0,
                    ep_runtime_alt=base1,
                    ep_dispatch_codec="mxfp8",
                    prefill_ep_runtime=pref0,
                    prefill_ep_runtime_alt=pref1,
                    prefill_ep_dispatch_codec="mxfp4",
                ),
                (pref0, pref1, "mxfp4"),
            )
        # 2-strip FullMainOnly prefill uses the prefill codec alias (isolated from 1-strip decode/verify).
        self.assertEqual(
            resolve(
                mode="prefill",
                encoder_only=False,
                ep_num_strips=2,
                ep_runtime=base0,
                ep_runtime_alt=base1,
                ep_dispatch_codec="mxfp8",
                prefill_ep_runtime=pref0,
                prefill_ep_runtime_alt=pref1,
                prefill_ep_dispatch_codec="mxfp4",
            ),
            (pref0, pref1, "mxfp4"),
        )
        # 1-strip FullMainOnly prefill MUST stay on base runtime (HeteroSplit safety!).
        self.assertEqual(
            resolve(
                mode="prefill",
                encoder_only=False,
                ep_num_strips=1,
                ep_runtime=base0,
                ep_runtime_alt=base1,
                ep_dispatch_codec="mxfp8",
                prefill_ep_runtime=pref0,
                prefill_ep_runtime_alt=pref1,
                prefill_ep_dispatch_codec="mxfp4",
            ),
            (base0, base1, "mxfp8"),
        )
        # Single-strip decode/verify and all draft layers stay on the base runtime;
        # two-strip verify/decode TBO waves use the isolated prefill codec alias.
        for mode in ("decode", "verify", "draft"):
            for strips in ((1,) if mode == "draft" else (1, 2)):
                expected = (
                    (base0, base1, "mxfp8")
                    if mode == "draft" or strips == 1
                    else (pref0, pref1, "mxfp4")
                )
                self.assertEqual(
                    resolve(
                        mode=mode,
                        encoder_only=False,
                        ep_num_strips=strips,
                        ep_runtime=base0,
                        ep_runtime_alt=base1,
                        ep_dispatch_codec="mxfp8",
                        prefill_ep_runtime=pref0,
                        prefill_ep_runtime_alt=pref1,
                        prefill_ep_dispatch_codec="mxfp4",
                    ),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()

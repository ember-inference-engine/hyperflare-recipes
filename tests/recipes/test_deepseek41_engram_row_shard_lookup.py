# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU proofs, contract tests, and compact SM12x CUDA parity tests for B6-204 (+ folded B6-25).

Covers:
1. Exact Graph Capture Pool VRAM, conditional prep declaration tensor
   (``cp_ep.engram_lookup`` when base does not reuse ``self.gathered``), and
   HBM R+W byte accounting across DeepSeek V4.1 CP4/CP2 prefill shapes.
2. Pure-stdlib bit-exact E4M3 x UE8M0 -> BF16 simulation across all 4 CP4
   Zig-Zag ranks, poisoned non-shard rows, ``prepared_tokens < T_CAP``,
   partial ``live_tokens`` splitting span B, E8M0 ``0 -> 2^-127`` and
   ``255 -> NaN``, invalid hashes (``-1``, ``>= table_rows``), and OOB
   ``num_tokens`` / ``row_indices`` fail-closed zeroing.
3. Static AST/wiring contracts for ``engram_row_shard_lookup.py`` and
   ``recipes/deepseek41/engram.py``, including folded B6-25
   ``PreparedEngram.project_gathered`` single-materialization 3D permuted views
   + ``torch.cat`` (separate TP prefill path, not additive with CP-local lookup)
   and CPU/torch bitwise parity across single, unequal multi-chunk, empty,
   A2A, and ``row_shard_indices`` cases.
4. Compact SM12x CUDA parity & CUDA-graph tests (< 50 MiB host RAM, zero
   external weights/goldens) exercising production
   ``can_use_direct_row_shard_lookup`` (positive + fail-closed negative cases)
   on real allocated ``EngramInputs`` + ``b12x.sequence.engram.build_geometry``,
   0-ULP parity against BOTH CPU reference and real ``PreparedEngramLookup``
   (compact non-resident scales mode), both ``HEADS_PER_CTA=1`` and
   ``HEADS_PER_CTA=4``, poisoned non-shard rows, CUDAGraph capture & replay
   inside ``PreparationSession``, and peak VRAM verification.
"""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import struct
import unittest

try:
    import torch
except ImportError:  # pragma: no cover - pure-stdlib CPU cells
    torch = None

from hyperflare_recipes.components.engram_row_shard_lookup import (
    ENGRAM_HEADS,
    ENGRAM_HEAD_DIM,
    ENGRAM_WIDTH,
    row_shard_lookup_heads_per_cta,
    row_shard_lookup_vram_bytes,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = REPO_ROOT / "hyperflare_recipes/components/engram_row_shard_lookup.py"
ENGRAM_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/engram.py"


def _e4m3fn_to_float(byte: int) -> float:
    sign = -1.0 if (byte & 0x80) else 1.0
    exp = (byte >> 3) & 0xF
    mant = byte & 0x7
    if exp == 0xF and mant == 0x7:
        return float("nan")
    if exp == 0:
        return sign * (mant / 8.0) * (2.0**-6)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def _e8m0_to_float(byte: int) -> float:
    if byte == 0:
        return 2.0**-127
    if byte == 255:
        return float("nan")
    return struct.unpack("<f", struct.pack("<I", byte << 23))[0]


def _f32_to_bf16_bits(val: float) -> int:
    if math.isnan(val):
        return 0x7FC0
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16) & 0xFFFF


def _zigzag_cp_indices(tokens: int, rank: int, cp_size: int) -> list[int]:
    half = tokens // 2
    st = half // cp_size
    s0_a = rank * st
    s0_b = (cp_size - 1 - rank) * st
    return list(range(s0_a, s0_a + st)) + list(range(half + s0_b, half + s0_b + st))


def _lookup_direct_ref(
    weights_u8: list[list[int]],
    scales_u8: list[list[int]],
    hashes: list[list[int]],
    row_indices: list[int],
    nt: int,
    *,
    t_cap: int,
    prepared_tokens: int,
    table_rows: int,
) -> list[list[int]]:
    """Pure-stdlib exact reference of _engram_row_shard_lookup_kernel (BF16 uint16 bits)."""
    out: list[list[int]] = []
    for t in row_indices:
        row_bits = [0] * ENGRAM_WIDTH
        if 0 <= nt <= t_cap and 0 <= t < prepared_tokens and t < nt:
            for head in range(ENGRAM_HEADS):
                h_id = hashes[t][head]
                if 0 <= h_id < table_rows:
                    local_row = t * ENGRAM_HEADS + head
                    w_row = weights_u8[local_row]
                    s_row = scales_u8[local_row]
                    base = head * ENGRAM_HEAD_DIM
                    for col in range(ENGRAM_HEAD_DIM):
                        q = _e4m3fn_to_float(w_row[col])
                        sc = _e8m0_to_float(s_row[col >> 5])
                        row_bits[base + col] = _f32_to_bf16_bits(q * sc)
        out.append(row_bits)
    return out


class EngramRowShardLookupStdlibTests(unittest.TestCase):
    """Pure-stdlib byte-accounting, bit-exact oracle, and AST wiring tests for B6-204."""

    def test_vram_and_hbm_byte_accounting_for_cp4_and_cp2(self) -> None:
        mib = 1024 * 1024
        # CP4 T=16384 -> local_rows=4096
        cp4_16k = row_shard_lookup_vram_bytes(16384, 4096)
        self.assertEqual(cp4_16k["old_peak_bytes"], 240 * mib)
        self.assertEqual(cp4_16k["new_peak_bytes"], 48 * mib)
        self.assertEqual(cp4_16k["saved_peak_bytes"], 192 * mib)
        self.assertEqual(cp4_16k["saved_prep_decl_bytes"], 192 * mib)
        # 2 Engram layers (L1 + L15) HBM R+W savings > 600 MiB/step
        self.assertGreater(2 * cp4_16k["saved_hbm_rw_bytes"] / mib, 600.0)

        # CP2 T=8192 -> local_rows=4096
        cp2_8k = row_shard_lookup_vram_bytes(8192, 4096)
        self.assertEqual(cp2_8k["old_peak_bytes"], 144 * mib)
        self.assertEqual(cp2_8k["new_peak_bytes"], 48 * mib)
        self.assertEqual(cp2_8k["saved_peak_bytes"], 96 * mib)

        # CP4 T=8192 -> local_rows=2048; T=4096 -> local_rows=1024
        self.assertEqual(row_shard_lookup_vram_bytes(8192, 2048)["saved_peak_bytes"], 96 * mib)
        self.assertEqual(row_shard_lookup_vram_bytes(4096, 1024)["saved_peak_bytes"], 48 * mib)

        self.assertEqual(row_shard_lookup_heads_per_cta(64), 1)
        self.assertEqual(row_shard_lookup_heads_per_cta(127), 1)
        self.assertEqual(row_shard_lookup_heads_per_cta(128), 4)
        self.assertEqual(row_shard_lookup_heads_per_cta(4096), 4)

        with self.assertRaises(ValueError):
            row_shard_lookup_vram_bytes(16, 0)
        with self.assertRaises(ValueError):
            row_shard_lookup_vram_bytes(16, 17)

    def test_pure_stdlib_dequant_oracle_covers_zigzag_e8m0_edges_partial_live_and_oob(self) -> None:
        t_cap, prepared_tokens, table_rows = 24, 16, 101
        cp_size = 4

        # Build canonical full-chunk table with real E4M3FN and E8M0 edge values.
        full_w = [[((r * 13 + c * 7) % 120) for c in range(ENGRAM_HEAD_DIM)] for r in range(t_cap * ENGRAM_HEADS)]
        full_s = [[125 + ((r + b) % 5) for b in range(8)] for r in range(t_cap * ENGRAM_HEADS)]
        full_h = [[(t * 17 + h) % table_rows for h in range(ENGRAM_HEADS)] for t in range(t_cap)]

        # Inject edge cases: E8M0=0 (2^-127), E8M0=255 (NaN), invalid hashes (-1, table_rows).
        full_s[2 * ENGRAM_HEADS + 0][0] = 0
        full_s[2 * ENGRAM_HEADS + 1][3] = 255
        full_h[2][2] = -1
        full_h[2][3] = table_rows

        for rank in range(cp_size):
            shard_idx = _zigzag_cp_indices(prepared_tokens, rank, cp_size)
            shard_set = set(shard_idx)
            # Poison all 75% non-shard rows with 0xFF to prove zero stray reads outside shard_idx.
            poisoned_w = [
                full_w[r] if (r // ENGRAM_HEADS) in shard_set else [0xFF] * ENGRAM_HEAD_DIM
                for r in range(t_cap * ENGRAM_HEADS)
            ]
            poisoned_s = [
                full_s[r] if (r // ENGRAM_HEADS) in shard_set else [0xFF] * 8
                for r in range(t_cap * ENGRAM_HEADS)
            ]
            poisoned_h = [
                full_h[t] if t in shard_set else [table_rows + 99] * ENGRAM_HEADS
                for t in range(t_cap)
            ]
            # Test full chunk, partial live_tokens cutting across spans, empty, and OOB nt.
            for nt in (0, 5, 11, prepared_tokens, -1, t_cap + 1):
                full_ref = _lookup_direct_ref(
                    full_w, full_s, full_h, list(range(prepared_tokens)), nt,
                    t_cap=t_cap, prepared_tokens=prepared_tokens, table_rows=table_rows,
                )
                expected = [full_ref[i] for i in shard_idx]
                actual = _lookup_direct_ref(
                    poisoned_w, poisoned_s, poisoned_h, shard_idx, nt,
                    t_cap=t_cap, prepared_tokens=prepared_tokens, table_rows=table_rows,
                )
                self.assertEqual(actual, expected, f"mismatch rank={rank} nt={nt}")

        # Out-of-bounds row_indices (-1 and prepared_tokens) fail closed to BF16 zeros.
        oob_actual = _lookup_direct_ref(
            full_w, full_s, full_h, [-1, prepared_tokens], prepared_tokens,
            t_cap=t_cap, prepared_tokens=prepared_tokens, table_rows=table_rows,
        )
        self.assertEqual(oob_actual, [[0] * ENGRAM_WIDTH, [0] * ENGRAM_WIDTH])

    def test_module_and_wiring_contracts(self) -> None:
        helper_src = HELPER_PATH.read_text(encoding="utf-8")
        engram_src = ENGRAM_PATH.read_text(encoding="utf-8")
        helper_tree = ast.parse(helper_src, filename=str(HELPER_PATH))
        engram_tree = ast.parse(engram_src, filename=str(ENGRAM_PATH))

        # Custom op has @register_fake, calls wait_for_readiness, converts uint8 -> float8_e4m3fn,
        # handles E8M0 0 -> 2^-127 and 255 -> NaN, uses num_warps=1 and do_not_specialize.
        self.assertIn('"flare::engram_row_shard_lookup"', helper_src)
        self.assertIn("@_engram_row_shard_lookup_op.register_fake", helper_src)
        self.assertIn("wait_for_readiness(", helper_src)
        self.assertIn("PreparedReadinessWait(", helper_src)
        self.assertIn("weights.view(torch.float8_e4m3fn)", helper_src)
        self.assertIn('do_not_specialize=("prepared_tokens",)', helper_src)
        self.assertIn("tl.where(exponent == 0, 2.0**-127, scale)", helper_src)
        self.assertIn('tl.where(exponent == 255, float("nan"), scale)', helper_src)
        self.assertIn("num_warps=1", helper_src)
        self.assertIn("local_rows <= 64", helper_src)

        # Strict compact non-resident shape gates in can_use_direct_row_shard_lookup
        # reject resident hash-indexed scales and compact-head (<24) layouts.
        self.assertIn("weights.shape[0] != t_cap * ENGRAM_HEADS", helper_src)
        self.assertIn("scales.shape[0] != t_cap * ENGRAM_HEADS", helper_src)

        # PreparedEngram wires direct_row_shard_lookup, reuses self.local[:local_mix_rows],
        # and skips index_select in project() when direct_row_shard_lookup is active.
        self.assertIn("can_use_direct_row_shard_lookup(", engram_src)
        self.assertIn("PreparedRowShardEngramLookup(", engram_src)
        self.assertIn("self.direct_row_shard_lookup = direct_row_shard", engram_src)
        self.assertIn('not getattr(self, "direct_row_shard_lookup", False)', engram_src)

        # Folded B6-25: PreparedEngram.project_gathered keeps noncontiguous 3D permuted
        # views in the comprehension and materializes once via cat / single-chunk contiguous.
        pg_node = next(
            item
            for node in ast.walk(engram_tree)
            if isinstance(node, ast.ClassDef) and node.name == "PreparedEngram"
            for item in node.body
            if isinstance(item, ast.FunctionDef) and item.name == "project_gathered"
        )
        pg_src = ast.unparse(pg_node)
        self.assertNotIn("direct_row_shard_lookup", pg_src)
        self.assertIn("chunk.view(world, -1, cols).permute(1, 0, 2)", pg_src)
        self.assertNotIn(".reshape(-1, 6144)", pg_src)
        self.assertIn("views[0].contiguous().view(-1, world * cols)", pg_src)
        self.assertIn("torch.cat(views, dim=0).view(-1, world * cols)", pg_src)
        self.assertIn("self.row_shard_indices is not None", pg_src)
        self.assertIn("torch.index_select(full, 0, self.row_shard_indices)", pg_src)
        comp = next(n for n in ast.walk(pg_node) if isinstance(n, ast.ListComp))
        comp_src = ast.unparse(comp)
        self.assertIn("permute(1, 0, 2)", comp_src)
        self.assertNotIn("reshape", comp_src)
        self.assertNotIn("contiguous", comp_src)
        self.assertNotIn("copy_", comp_src)
        # TP single-materialization transient plane accounting (separate from CP-local lookup):
        # 4096 tokens x 6144 BF16 = 48 MiB avoided per-chunk copy peak on multi-chunk TP gathers.
        self.assertEqual(4096 * ENGRAM_WIDTH * 2, 48 * 1024 * 1024)
        self.assertTrue(any(isinstance(n, ast.ClassDef) and n.name == "PreparedRowShardEngramLookup" for n in helper_tree.body))

    def test_prepared_row_shard_lookup_functional_releases_declaration_count_and_output(self) -> None:
        helper_src = HELPER_PATH.read_text()
        helper_tree = ast.parse(helper_src)
        cls_node = next(
            n for n in helper_tree.body if isinstance(n, ast.ClassDef) and n.name == "PreparedRowShardEngramLookup"
        )
        ns = {}
        mod = ast.Module(body=[cls_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, str(HELPER_PATH), "exec"), ns)
        cls = ns["PreparedRowShardEngramLookup"]

        class _FakeWait:
            def __init__(self) -> None:
                self.sessions = []

            def functional(self, *, session=None):
                self.sessions.append(session)
                return self

        lookup = object.__new__(cls)
        lookup.wait = _FakeWait()
        lookup.count = object()
        lookup.output = object()
        sentinel_session = object()
        returned = lookup.functional(session=sentinel_session)
        self.assertIs(returned, lookup)
        self.assertEqual(lookup.wait.sessions, [sentinel_session])
        self.assertIsNone(lookup.count)
        self.assertIsNone(lookup.output)
        with self.assertRaisesRegex(ValueError, "explicit count tensor"):
            lookup(object())


@unittest.skipUnless(torch is not None, "torch required for project_gathered parity test")
class EngramProjectGatheredTorchTests(unittest.TestCase):
    """Bitwise torch parity tests for folded B6-25 single-materialization project_gathered."""

    def test_project_gathered_single_materialization_parity(self) -> None:
        from hyperflare_recipes.recipes.deepseek41.engram import PreparedEngram

        class _ProjStub:
            def __init__(self):
                self.seen = []

            def __call__(self, full):
                self.seen.append(full)
                return full

        class _EngramStub:
            def __init__(self, world, cols, row_shard_indices=None, use_all_to_all=False):
                self.world_size = world
                self.local_cols = cols
                self.row_shard_indices = row_shard_indices
                self.use_all_to_all = use_all_to_all
                self.projection = _ProjStub()

        def _ref(chunks, world, cols, row_shard_indices=None, use_all_to_all=False):
            reordered = [
                chunk.view(world, -1, cols).permute(1, 0, 2).reshape(-1, world * cols)
                for chunk in chunks
            ]
            full = reordered[0].contiguous() if len(reordered) == 1 else torch.cat(reordered, dim=0)
            if row_shard_indices is not None and not use_all_to_all:
                full = torch.index_select(full, 0, row_shard_indices)
            return full

        for world, cols in ((1, 6), (4, 6), (8, 3)):
            gen = torch.Generator().manual_seed(6250 + world * 13 + cols)
            for chunk_rows in ((7,), (3, 5), (2, 4, 1, 3)):
                chunks = [
                    torch.randn((world, r, cols), generator=gen).to(torch.bfloat16).contiguous()
                    for r in chunk_rows
                ]
                total = sum(chunk_rows)
                for use_a2a in (False, True):
                    for idx in (None, torch.tensor([0, total - 1, 1, 1, 0], dtype=torch.int64)):
                        stub = _EngramStub(world, cols, row_shard_indices=idx, use_all_to_all=use_a2a)
                        actual = PreparedEngram.project_gathered(stub, chunks)
                        expected = _ref(chunks, world, cols, idx, use_a2a)
                        self.assertEqual(tuple(actual.shape), tuple(expected.shape))
                        self.assertTrue(actual.is_contiguous())
                        self.assertTrue(torch.equal(actual, expected))
                        self.assertTrue(torch.equal(stub.projection.seen[0], expected))

        # Empty single chunk preserves (0, world * cols) shape and contiguity.
        empty = torch.empty((4, 0, 6), dtype=torch.bfloat16)
        stub_empty = _EngramStub(4, 6)
        got_empty = PreparedEngram.project_gathered(stub_empty, [empty])
        self.assertEqual(tuple(got_empty.shape), (0, 24))
        self.assertTrue(got_empty.is_contiguous())


def _has_cuda_test_env() -> bool:
    return bool(
        torch is not None
        and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
    )


@unittest.skipUnless(_has_cuda_test_env(), "FLARE_RUN_CUDA_TESTS=1 and CUDA + torch required")
class EngramRowShardLookupCudaTests(unittest.TestCase):
    """Compact SM12x CUDA 0-ULP parity & CUDA-graph tests (< 50 MiB host RAM, zero external weights)."""

    def test_row_shard_engram_lookup_0ulp_parity_vs_reference_and_cudagraph_cuda(self) -> None:
        from types import SimpleNamespace
        from b12x.preparation import PreparationSession
        from b12x.sequence import engram as b12x_engram
        from ignition.components.engram import EngramInputs, PreparedEngramLookup
        from ignition.components.readiness import ReadinessTimings
        from torch.fx.experimental.proxy_tensor import make_fx

        from hyperflare_recipes.components.engram_row_shard_lookup import (
            PreparedRowShardEngramLookup,
            can_use_direct_row_shard_lookup,
            launch_engram_row_shard_lookup,
        )

        device = torch.device("cuda:0")
        geometry = b12x_engram.build_geometry(layer_ids=(1,), base_table_size=101, compressed_vocab_size=32)
        table_rows = int(geometry.num_embeddings[0])
        t_cap = 512
        prepared_tokens = 256  # Exercises prepared_tokens < T_CAP (shared tables.inputs across CP rungs).
        gen = torch.Generator(device="cpu").manual_seed(62041)

        # Reference full-chunk compact non-resident FP8 weights (uint8) + E8M0 scales + hashes.
        full_w_fp8 = (torch.randint(-7, 8, (t_cap * ENGRAM_HEADS, ENGRAM_HEAD_DIM), generator=gen).float() * 0.25).to(
            torch.float8_e4m3fn
        )
        full_w_u8 = full_w_fp8.view(torch.uint8).contiguous()
        full_s_u8 = torch.randint(123, 132, (t_cap * ENGRAM_HEADS, 8), generator=gen, dtype=torch.uint8).contiguous()
        full_h = torch.randint(0, table_rows, (t_cap, ENGRAM_HEADS), generator=gen, dtype=torch.int64).contiguous()

        # Inject all edge cases inside CP4 rank-2 Zig-Zag spans ([64..96) and [160..192)):
        # E8M0=0 (2^-127), E8M0=255 (NaN), invalid hashes (-1 and table_rows).
        full_s_u8[65 * ENGRAM_HEADS + 0, 0] = 0
        full_s_u8[65 * ENGRAM_HEADS + 1, 4] = 255
        full_h[66, 3] = -1
        full_h[66, 7] = table_rows
        full_s_u8[170 * ENGRAM_HEADS + 2, 2] = 0
        full_h[171, 11] = -1

        def ref_full_lookup_cpu(nt_val: int) -> torch.Tensor:
            out = torch.zeros((prepared_tokens, ENGRAM_HEADS, ENGRAM_HEAD_DIM), dtype=torch.bfloat16)
            if not (0 <= nt_val <= t_cap):
                return out.view(prepared_tokens, ENGRAM_WIDTH)
            n_eff = min(nt_val, prepared_tokens)
            if n_eff == 0:
                return out.view(prepared_tokens, ENGRAM_WIDTH)
            q = full_w_u8[: n_eff * ENGRAM_HEADS].view(torch.float8_e4m3fn).float().view(n_eff, ENGRAM_HEADS, ENGRAM_HEAD_DIM)
            exp = full_s_u8[: n_eff * ENGRAM_HEADS].to(torch.int32).view(n_eff, ENGRAM_HEADS, 8)
            sc = (exp << 23).view(torch.float32)
            sc = torch.where(exp == 0, torch.full_like(sc, 2.0**-127), sc)
            sc = torch.where(exp == 255, torch.full_like(sc, float("nan")), sc)
            deq = (q * sc.repeat_interleave(32, dim=-1)).to(torch.bfloat16)
            valid_h = (full_h[:n_eff] >= 0) & (full_h[:n_eff] < table_rows)
            out[:n_eff] = torch.where(valid_h[:, :, None], deq, torch.zeros_like(deq))
            return out.view(prepared_tokens, ENGRAM_WIDTH)

        def _assert_bf16_bits_equal(got: torch.Tensor, expected: torch.Tensor, label: str) -> None:
            got_u16 = got.view(torch.uint16)
            exp_u16 = expected.view(torch.uint16)
            got_nan = torch.isnan(got)
            exp_nan = torch.isnan(expected)
            self.assertTrue(torch.equal(got_nan, exp_nan), f"NaN mask mismatch {label}")
            self.assertTrue(
                torch.equal(torch.where(exp_nan, 0, got_u16), torch.where(exp_nan, 0, exp_u16)),
                f"BF16 bit mismatch {label}",
            )

        # Assert production can_use_direct_row_shard_lookup gate on real allocated EngramInputs + geometry.
        gate_frame = torch.zeros((1,), dtype=torch.int32, device=device)
        gate_timings = ReadinessTimings.allocate(gate_frame, 1)
        gate_inputs = EngramInputs.allocate(t_cap, device, timings=gate_timings)
        self.assertTrue(
            can_use_direct_row_shard_lookup(gate_inputs, tokens=prepared_tokens, geometry=geometry, layer=1, device=device),
            "production gate rejected valid allocated compact non-resident EngramInputs",
        )
        # Fail-closed negative checks: wrong layer, tokens > t_cap, CPU device, wrong dtype,
        # resident hash-indexed scale shape (!= t_cap * 24), missing ready.cuda_event, compact heads (<24).
        self.assertFalse(can_use_direct_row_shard_lookup(gate_inputs, tokens=prepared_tokens, geometry=geometry, layer=99, device=device))
        self.assertFalse(can_use_direct_row_shard_lookup(gate_inputs, tokens=t_cap + 1, geometry=geometry, layer=1, device=device))
        self.assertFalse(can_use_direct_row_shard_lookup(gate_inputs, tokens=prepared_tokens, geometry=geometry, layer=1, device=torch.device("cpu")))
        bad_dtype_inputs = SimpleNamespace(
            weights=torch.empty((t_cap * ENGRAM_HEADS, ENGRAM_HEAD_DIM), dtype=torch.bfloat16, device=device),
            scales=gate_inputs.scales,
            hashes=gate_inputs.hashes,
            ready=gate_inputs.ready,
            timings=gate_inputs.timings,
            interval=gate_inputs.interval,
        )
        self.assertFalse(can_use_direct_row_shard_lookup(bad_dtype_inputs, tokens=prepared_tokens, geometry=geometry, layer=1, device=device))
        resident_scale_rows = table_rows if table_rows != t_cap * ENGRAM_HEADS else t_cap * ENGRAM_HEADS + 16
        resident_scale_inputs = SimpleNamespace(
            weights=gate_inputs.weights,
            scales=torch.empty((resident_scale_rows, 8), dtype=torch.uint8, device=device),
            hashes=gate_inputs.hashes,
            ready=gate_inputs.ready,
            timings=gate_inputs.timings,
            interval=gate_inputs.interval,
        )
        self.assertFalse(can_use_direct_row_shard_lookup(resident_scale_inputs, tokens=prepared_tokens, geometry=geometry, layer=1, device=device))
        no_event_inputs = SimpleNamespace(
            weights=gate_inputs.weights,
            scales=gate_inputs.scales,
            hashes=gate_inputs.hashes,
            ready=SimpleNamespace(),
            timings=gate_inputs.timings,
            interval=gate_inputs.interval,
        )
        self.assertFalse(can_use_direct_row_shard_lookup(no_event_inputs, tokens=prepared_tokens, geometry=geometry, layer=1, device=device))
        compact_head_inputs = SimpleNamespace(
            weights=torch.empty((t_cap * 6, ENGRAM_HEAD_DIM), dtype=torch.uint8, device=device),
            scales=torch.empty((t_cap * 6, 8), dtype=torch.uint8, device=device),
            hashes=torch.empty((t_cap, 6), dtype=torch.int64, device=device),
            ready=gate_inputs.ready,
            timings=gate_inputs.timings,
            interval=gate_inputs.interval,
        )
        self.assertFalse(can_use_direct_row_shard_lookup(compact_head_inputs, tokens=prepared_tokens, geometry=geometry, layer=1, device=device))
        del gate_inputs, gate_timings, gate_frame

        # Exercise BOTH HEADS_PER_CTA=1 (CP4 local_rows=64) and HEADS_PER_CTA=4 (CP2 local_rows=128).
        for cp_size, rank in ((4, 2), (2, 1)):
            with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
                idx_list = _zigzag_cp_indices(prepared_tokens, rank, cp_size)
                local_rows = len(idx_list)
                row_indices = torch.tensor(idx_list, dtype=torch.int64, device=device)

                # Clean unpoisoned full compact non-resident inputs for real b12x PreparedEngramLookup.
                ref_frame = torch.zeros((1,), dtype=torch.int32, device=device)
                ref_timings = ReadinessTimings.allocate(ref_frame, 1)
                full_inputs = EngramInputs.allocate(t_cap, device, timings=ref_timings)
                full_inputs.weights.view(torch.uint8).copy_(full_w_u8.to(device))
                full_inputs.scales.view(torch.uint8).copy_(full_s_u8.to(device))
                full_inputs.hashes.copy_(full_h.to(device))
                ref_count = torch.tensor([prepared_tokens], dtype=torch.int32, device=device)
                full_out_ex = torch.empty((prepared_tokens, ENGRAM_WIDTH), dtype=torch.bfloat16, device=device)
                ref_source = torch.zeros((prepared_tokens, 4, 64), dtype=torch.bfloat16, device=device)
                ref_lookup = PreparedEngramLookup(
                    full_inputs,
                    full_out_ex,
                    ref_count,
                    layer=1,
                    token_map=tuple(range(32)),
                    geometry=geometry,
                    session=session,
                    name=f"b6204_b12x_compact_ref_cp{cp_size}_r{rank}",
                    world_size=1,
                ).functional(session=session)

                # Poison ALL non-shard rows with 0xFF (FP8 NaN / E8M0 NaN) & invalid hashes to prove
                # zero reads outside this rank's Zig-Zag shard.
                w_dev = torch.full_like(full_w_u8, 0xFF, device=device)
                s_dev = torch.full_like(full_s_u8, 0xFF, device=device)
                h_dev = torch.full_like(full_h, table_rows + 17, device=device)
                for t in idx_list:
                    w_dev[t * ENGRAM_HEADS : (t + 1) * ENGRAM_HEADS].copy_(
                        full_w_u8[t * ENGRAM_HEADS : (t + 1) * ENGRAM_HEADS].to(device)
                    )
                    s_dev[t * ENGRAM_HEADS : (t + 1) * ENGRAM_HEADS].copy_(
                        full_s_u8[t * ENGRAM_HEADS : (t + 1) * ENGRAM_HEADS].to(device)
                    )
                    h_dev[t].copy_(full_h[t].to(device))

                frame = torch.zeros((1,), dtype=torch.int32, device=device)
                timings = ReadinessTimings.allocate(frame, 1)
                inputs = EngramInputs.allocate(t_cap, device, timings=timings)
                inputs.weights.view(torch.uint8).copy_(w_dev)
                inputs.scales.view(torch.uint8).copy_(s_dev)
                inputs.hashes.copy_(h_dev)
                self.assertTrue(
                    can_use_direct_row_shard_lookup(inputs, tokens=prepared_tokens, geometry=geometry, layer=1, device=device)
                )
                ready = inputs.ready
                ready.record(torch.cuda.current_stream(device))
                count = torch.tensor([prepared_tokens], dtype=torch.int32, device=device)
                out_ex = torch.empty((local_rows, ENGRAM_WIDTH), dtype=torch.bfloat16, device=device)
                source = torch.zeros((local_rows, 4, 64), dtype=torch.bfloat16, device=device)

                op = PreparedRowShardEngramLookup(
                    inputs,
                    row_indices,
                    out_ex,
                    count,
                    tokens=prepared_tokens,
                    table_rows=table_rows,
                    session=session,
                    name=f"b6204_cp{cp_size}_r{rank}",
                    barrier=None,
                ).functional(session=session)

                # Verify FX trace emits flare.engram_row_shard_lookup and ZERO index_select.
                gm = make_fx(
                    lambda s, c: op(s, c),
                    tracing_mode="fake",
                    _allow_non_fake_inputs=True,
                )(source, count)
                fx_ops = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
                self.assertTrue(any("engram_row_shard_lookup" in s for s in fx_ops), fx_ops)
                self.assertFalse(any("index_select" in s for s in fx_ops), fx_ops)

                # Warmup + capture in CUDA Graph (inside PreparationSession.capture()).
                _ = op(source, count)
                full_inputs.ready.record(torch.cuda.current_stream(device))
                _ = ref_lookup(ref_source, ref_count)
                torch.cuda.synchronize(device)
                graph = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(graph):
                    captured_out = op(source, count)

                # Replay across full chunk, partial live_tokens splitting span B, empty, and OOB nt.
                for nt_val in (prepared_tokens, 175, 70, 0, -1, t_cap + 1):
                    count.fill_(nt_val)
                    ref_count.fill_(nt_val)
                    captured_out.fill_(-17.0)
                    ready.record(torch.cuda.current_stream(device))
                    graph.replay()
                    full_inputs.ready.record(torch.cuda.current_stream(device))
                    b12x_full_out = ref_lookup(ref_source, ref_count)
                    torch.cuda.synchronize(device)

                    expected_cpu = ref_full_lookup_cpu(nt_val)[idx_list].to(device)
                    expected_b12x = torch.index_select(b12x_full_out, 0, row_indices)
                    _assert_bf16_bits_equal(captured_out, expected_cpu, f"vs-cpu cp={cp_size} nt={nt_val}")
                    _assert_bf16_bits_equal(captured_out, expected_b12x, f"vs-b12x-compact cp={cp_size} nt={nt_val}")

                # Verify eager allocation never materializes a full (prepared_tokens, 6144) BF16 buffer.
                count.fill_(prepared_tokens)
                ready.record(torch.cuda.current_stream(device))
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                base_mem = torch.cuda.memory_allocated(device)
                direct_out = op(source, count)
                torch.cuda.synchronize(device)
                peak_delta = torch.cuda.max_memory_allocated(device) - base_mem
                full_plane_bytes = prepared_tokens * ENGRAM_WIDTH * 2
                self.assertLess(
                    peak_delta,
                    full_plane_bytes,
                    f"direct lookup peak {peak_delta} B >= full plane {full_plane_bytes} B",
                )
                self.assertEqual(tuple(direct_out.shape), (local_rows, ENGRAM_WIDTH))

                # Also verify OOB row_indices (-1, prepared_tokens) fail closed to zeros on CUDA.
                oob_idx = torch.tensor([-1, prepared_tokens], dtype=torch.int64, device=device)
                oob_out = torch.full((2, ENGRAM_WIDTH), -9.0, dtype=torch.bfloat16, device=device)
                launch_engram_row_shard_lookup(
                    w_dev, s_dev, h_dev, oob_idx, count, oob_out,
                    prepared_tokens=prepared_tokens, table_rows=table_rows,
                )
                torch.cuda.synchronize(device)
                self.assertTrue(torch.equal(oob_out, torch.zeros_like(oob_out)))
                graph.reset()


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU proofs, contract tests, and compact SM12x CUDA parity tests for B6-203.

Covers:
1. ``compact_head_chunk_plan`` across all DeepSeek V4.1 DP4-EP4 & SA-16 verify
   shapes plus exact Graph Capture Pool FP32 target peak VRAM accounting.
2. Pure-stdlib mathematical simulation of ``_slice_compact_chunk_meta_kernel``
   covering variable per-request lengths, empty tail chunks, cross-chunk
   duplicate slot masking, out-of-range ``live_rows`` fail-closed semantics,
   and overflow ``query_start_loc > T`` clamping.
3. Static AST/wiring contracts for ``compact_chunked_verify.py``,
   ``vocabulary_logprobs.py``, ``decoder.py``, and ``parallel_draft.py``
   (preserving backward compatibility for ``PreparedStagedLogprobs`` and
   ``PreparedDecoder.head_chunk_rows`` with zero edits to ``speculation.py``).
4. Compact SM12x CUDA parity tests (< 100 MiB host RAM, zero external weights):
   - End-to-end CUDA-graph bit-exact parity of compact-chunked in-place verify
     using real ``PreparedVocabularyProjection(..., live_tokens_gating=True)``
     (monolithic ``M=64`` vs chunked ``M=24``) +
     ``PreparedStagedLogprobs.stage_compact_chunk`` vs monolithic compact
     in-place verify, including initialized ``req.pending_token`` for positive
     emissions and non-zero published logprobs, exact two-row cross-chunk
     duplicate slot (unused slot ``19`` on rows 1 & 8), permuted queried slot
     (``slots[5] = 18 != 5``), post-commit ``rng.target_offset`` &
     ``req.generated_tokens`` parity, empty tail chunk, variable lengths,
     block-scaled BF16 drafts + point-mass suffix tail, logical live-row
     conservation (``sum(chunk_live_tokens) == total_active_tokens``; note
     device-level skipped BF16 GEMM tile work occurs when ``bf16_gemv``
     selects a ``live_tokens``-capable backend at production LM-head shapes),
     and both ``top20`` and ``token_ids`` logprobs.
   - Fail-closed parity on OOB ``live_rows`` (``-1``, ``B + 1``) and overflow
     ``query_start_loc > T``.
"""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import unittest

try:
    import torch
except ImportError:  # pragma: no cover - CPU cells without torch
    torch = None

from hyperflare_recipes.components.compact_chunked_verify import compact_head_chunk_plan


REPO_ROOT = Path(__file__).resolve().parents[2]
COMPACT_CHUNK_PATH = REPO_ROOT / "hyperflare_recipes/components/compact_chunked_verify.py"
PARALLEL_DRAFT_PATH = REPO_ROOT / "hyperflare_recipes/components/parallel_draft.py"
LOGPROBS_PATH = REPO_ROOT / "hyperflare_recipes/components/vocabulary_logprobs.py"
DECODER_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/decoder.py"


def _slice_meta_ref(
    query_start_loc: list[int],
    token_requests: list[int],
    sample_indices: list[int],
    full_slots: list[int],
    full_live_mask: list[bool],
    full_live_rows: int,
    *,
    b0: int,
    batch: int,
    chunk_batch: int,
    width: int,
    token_capacity: int,
    chunk_rows: int,
) -> dict[str, object]:
    """Pure-stdlib exact reference of _slice_compact_chunk_meta_kernel."""
    q_start = min(max(query_start_loc[b0], 0), token_capacity)
    q_end = min(max(query_start_loc[b0 + chunk_batch], q_start), token_capacity)
    n_chunk = min(q_end - q_start, chunk_rows)
    live_c = (
        min(max(full_live_rows - b0, 0), chunk_batch)
        if 0 <= full_live_rows <= batch
        else 0
    )
    slots_c = [
        full_slots[b0 + r] if full_live_mask[b0 + r] else -1
        for r in range(chunk_batch)
    ]
    qsl_c = [
        min(max(query_start_loc[b0 + r], q_start), q_start + n_chunk) - q_start
        for r in range(chunk_batch + 1)
    ]
    tok_req_c = []
    for i in range(chunk_rows):
        if i < n_chunk:
            req_g = token_requests[q_start + i]
            tok_req_c.append(req_g - b0 if b0 <= req_g < b0 + chunk_batch else -1)
        else:
            tok_req_c.append(-1)
    si_c = []
    for s in range(chunk_batch * width):
        raw_si = sample_indices[b0 * width + s]
        si_c.append(raw_si - q_start if q_start <= raw_si < q_start + n_chunk else -1)
    return {
        "q_start": q_start,
        "live_tokens": n_chunk,
        "live_rows": live_c,
        "slots": slots_c,
        "query_start_loc": qsl_c,
        "token_requests": tok_req_c,
        "sample_indices": si_c,
    }


class CompactChunkedVerifyStdlibTests(unittest.TestCase):
    """Pure-stdlib proofs and contract tests for B6-203."""

    def test_compact_head_chunk_plan_deepseek41_production_shapes(self) -> None:
        # Production DP4-EP4 & SA-16 shapes: (batch, width, token_capacity) -> (chunk_batch, chunk_rows)
        cases = (
            ((256, 8, 1536), (64, 512)),   # C=256 No-SA packed-verify (4 chunks, -500 MiB/rank net)
            ((256, 8, 1024), (64, 512)),   # C=256 mid rung (4 chunks, -247.5 MiB/rank net)
            ((256, 8, 512), None),         # chunk_rows == T: skip unnecessary chunking
            ((256, 6, 1152), (64, 384)),   # C=256 D=5 packed-verify (4 chunks, -375 MiB/rank net)
            ((256, 16, 4096), (32, 512)),  # C=256 SA-16 max rung (8 chunks, -1,762.5 MiB/rank net)
            ((256, 16, 2048), (32, 512)),  # C=256 SA-16 mid rung (8 chunks, -752.5 MiB/rank net)
            ((128, 8, 768), (32, 256)),    # C=128 packed-verify (4 chunks, -250 MiB/rank net)
            ((128, 6, 576), (32, 192)),    # C=128 D=5 packed-verify (4 chunks, -187.5 MiB/rank net)
            ((64, 16, 1024), (16, 256)),   # C=64 SA-16 (4 chunks, -376 MiB/rank net)
            ((64, 8, 384), (32, 256)),     # C=64 packed-verify (2 chunks, -60.6 MiB/rank net)
            ((32, 8, 256), None),          # <= 256 tokens: zero overhead on small batches
            ((16, 8, 128), None),
            ((1, 8, 8), None),
        )
        for (b, w, t), expected in cases:
            self.assertEqual(compact_head_chunk_plan(b, w, t), expected, f"shape={(b, w, t)}")

        # Exact target peak VRAM accounting (DeepSeek V4.1 V=129280, H=5120, FP32 logits, BF16 hidden_chunk).
        vocab, hidden_dim = 129280, 5120
        mib = 1024 * 1024
        for (b, w, t), min_saved_mib in (((256, 8, 1536), 499.0), ((256, 16, 4096), 1760.0)):
            cb, cr = compact_head_chunk_plan(b, w, t)
            self.assertEqual(b % cb, 0)
            mono_bytes = t * vocab * 4
            chunk_bytes = cr * vocab * 4 + cr * hidden_dim * 2
            saved_mib = (mono_bytes - chunk_bytes) / mib
            self.assertGreater(saved_mib, min_saved_mib)

    def test_slice_meta_ref_preserves_totals_cross_chunk_dups_and_overflow_bounds(self) -> None:
        batch, width, token_capacity, chunk_batch, chunk_rows = 16, 6, 64, 4, 24
        lengths = [6, 3, 5, 2, 4, 1, 6, 2, 4, 5, 0, 3, 0, 0, 0, 0]
        live_rows = 12
        qsl = [0]
        for length in lengths:
            qsl.append(qsl[-1] + length)
        total_active = qsl[-1]
        self.assertEqual(total_active, 41)

        token_requests = [-1] * token_capacity
        sample_indices = [0] * (batch * width)
        for r, length in enumerate(lengths):
            for c in range(length):
                t = qsl[r] + c
                token_requests[t] = r
            for c in range(width):
                sample_indices[r * width + c] = min(max(qsl[r] + c, 0), token_capacity - 1)

        # Cross-chunk duplicate slot: unused slot 19 shared by EXACTLY two rows —
        # row 1 (chunk 0) and row 8 (chunk 2) — while row 7 keeps its unique slot 7,
        # and row 5 is permuted to slot 18 (slot != row).
        full_slots = list(range(batch))
        full_slots[1] = 19
        full_slots[8] = 19
        full_slots[5] = 18
        full_live_mask = [r < live_rows and r not in (1, 8) for r in range(batch)]

        sum_live_tokens = 0
        for b0 in range(0, batch, chunk_batch):
            res = _slice_meta_ref(
                qsl, token_requests, sample_indices, full_slots, full_live_mask, live_rows,
                b0=b0, batch=batch, chunk_batch=chunk_batch, width=width,
                token_capacity=token_capacity, chunk_rows=chunk_rows,
            )
            sum_live_tokens += res["live_tokens"]
            if b0 == 0:
                self.assertEqual(res["slots"][1], -1)  # cross-chunk dup masked in chunk 0
                self.assertEqual(res["slots"][0], 0)
            elif b0 == 4:
                self.assertEqual(res["slots"][1], 18)  # permuted valid slot preserved
                self.assertEqual(res["slots"][3], 7)   # row 7 stays live & unique
            elif b0 == 8:
                self.assertEqual(res["slots"][0], -1)  # cross-chunk dup masked in chunk 2
                self.assertEqual(res["slots"][1], 9)
            elif b0 == 12:
                # Empty tail chunk executes 0 LM-head tokens and marks all token requests inactive.
                self.assertEqual(res["live_tokens"], 0)
                self.assertEqual(res["live_rows"], 0)
                self.assertTrue(all(x == -1 for x in res["token_requests"]))
                self.assertTrue(all(x == -1 for x in res["sample_indices"]))
            # Verify every active column maps back to the exact original compact token index.
            for r in range(chunk_batch):
                g = b0 + r
                for c in range(lengths[g]):
                    local_si = res["sample_indices"][r * width + c]
                    self.assertEqual(res["q_start"] + local_si, sample_indices[g * width + c])
                    self.assertEqual(res["token_requests"][local_si], r)
                    self.assertEqual(local_si - res["query_start_loc"][r], c)
        self.assertEqual(sum_live_tokens, total_active)

        # OOB live_rows (-1 and batch + 1) fail closed across all chunks.
        for bad_live in (-1, batch + 1):
            all_false = [False] * batch
            for b0 in range(0, batch, chunk_batch):
                res = _slice_meta_ref(
                    qsl, token_requests, sample_indices, full_slots, all_false, bad_live,
                    b0=b0, batch=batch, chunk_batch=chunk_batch, width=width,
                    token_capacity=token_capacity, chunk_rows=chunk_rows,
                )
                self.assertEqual(res["live_rows"], 0)
                self.assertTrue(all(s == -1 for s in res["slots"]))

        # Overflow query_start_loc (> token_capacity) stays strictly clamped in [0, token_capacity]
        # and marks out-of-range sample_indices as -1.
        overflow_qsl = [0, 20, 40, 60, 80] + [80] * (batch - 4)
        res_ov = _slice_meta_ref(
            overflow_qsl, token_requests, list(range(batch * width)), full_slots, full_live_mask, live_rows,
            b0=0, batch=batch, chunk_batch=chunk_batch, width=width,
            token_capacity=token_capacity, chunk_rows=chunk_rows,
        )
        self.assertEqual(res_ov["q_start"], 0)
        self.assertEqual(res_ov["live_tokens"], chunk_rows)
        self.assertLessEqual(max(res_ov["sample_indices"]), chunk_rows - 1)
        self.assertEqual(res_ov["query_start_loc"][-1], chunk_rows)

    def test_module_and_wiring_contracts(self) -> None:
        cc_src = COMPACT_CHUNK_PATH.read_text(encoding="utf-8")
        pd_src = PARALLEL_DRAFT_PATH.read_text(encoding="utf-8")
        lp_src = LOGPROBS_PATH.read_text(encoding="utf-8")
        dec_src = DECODER_PATH.read_text(encoding="utf-8")

        for src, path in (
            (cc_src, COMPACT_CHUNK_PATH),
            (pd_src, PARALLEL_DRAFT_PATH),
            (lp_src, LOGPROBS_PATH),
            (dec_src, DECODER_PATH),
        ):
            ast.parse(src, filename=str(path))

        # Decoder exposes compact_head_chunk_rows separately from head_chunk_rows.
        self.assertIn("supports_compact_chunked_head = True", dec_src)
        self.assertIn("compact_head_chunk_rows: int | None = None", dec_src)

        # PreparedStagedLogprobs preserves legacy guard while enabling stage_compact_chunk.
        self.assertIn("cannot combine compact_rows with chunk_batch without chunk_compact_rows", lp_src)
        self.assertIn("def stage_compact_chunk(", lp_src)
        self.assertIn("LOCAL_INDICES: tl.constexpr = False", lp_src)

        # Fused single-launch acceptance chunk copy kernel present in compact_chunked_verify.py.
        self.assertIn("def _copy_acceptance_chunk_kernel(", cc_src)

        # parallel_draft wires compact chunking with dynamic_inputs=True, full-batch _live,
        # unconditional sliced query_limits, and full-batch commit acceptance.
        self.assertIn("_supports_compact_chunked_head", pd_src)
        self.assertIn('{"compact_head_chunk_rows": self.compact_chunk_rows}', pd_src)
        self.assertIn('chunk_limit_kwargs = {"token_limits": query_limits[b0:b1]}', pd_src)
        self.assertIn("operation.functional(session=self.owner.session, dynamic_inputs=True)", pd_src)
        self.assertIn("_speculation_live(", pd_src)
        self.assertIn("copy_acceptance_chunk(acceptance, acc_c, b0, compact_chunk_batch)", pd_src)
        # Gated compact chunks skip tail-zero stores and dead metadata loads.
        self.assertIn("ZERO_TAIL: tl.constexpr = True", cc_src)
        self.assertIn("elif ZERO_TAIL:", cc_src)
        self.assertIn("mask=in_s & (n_chunk > 0)", cc_src)
        self.assertIn("mask=in_r & is_live", cc_src)
        self.assertIn("zero_tail=not head_live_gating", pd_src)
        self.assertIn("zero_tail: bool = True", cc_src)

    def test_zero_tail_gather_contract_matches_gated_head_semantics(self) -> None:
        # Pure-stdlib simulation of the CUDA gather kernel's row loop for both modes:
        # gated heads only read rows < n_chunk, so zero_tail=False may keep sentinel
        # tail values and an empty chunk performs zero updates; zero_tail=True clears
        # the inactive tail for non-gated consumers.
        chunk_rows, n_chunk = 8, 3
        active = [10 + i for i in range(n_chunk)]

        def gather(initial, *, zero_tail, live_tokens):
            out = list(initial)
            for row in range(chunk_rows):
                if row < live_tokens:
                    out[row] = active[row]
                elif zero_tail:
                    out[row] = 0
            return out

        sentinel = [99] * chunk_rows
        gated = gather(sentinel, zero_tail=False, live_tokens=n_chunk)
        self.assertEqual(gated[:n_chunk], active)
        self.assertEqual(gated[n_chunk:], [99] * (chunk_rows - n_chunk))
        ungated = gather(sentinel, zero_tail=True, live_tokens=n_chunk)
        self.assertEqual(ungated[:n_chunk], active)
        self.assertEqual(ungated[n_chunk:], [0] * (chunk_rows - n_chunk))

        empty_sentinel = [77] * chunk_rows
        self.assertEqual(gather(empty_sentinel, zero_tail=False, live_tokens=0), empty_sentinel)
        self.assertEqual(gather(empty_sentinel, zero_tail=True, live_tokens=0), [0] * chunk_rows)


def _has_cuda_test_env() -> bool:
    return bool(
        torch is not None
        and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
    )


def _configure_synthetic_requests(req, *, slots_cap: int, vocab: int) -> None:
    from ignition.components.sampling import RUNNING

    device = req.status.device
    req.status[:slots_cap].fill_(RUNNING)
    req.generation[:slots_cap].copy_(torch.arange(10, 10 + slots_cap, dtype=torch.int64, device=device))
    req.consumed_tokens[:slots_cap].fill_(24)
    req.seed[:slots_cap].copy_(torch.arange(500, 500 + slots_cap, dtype=torch.int64, device=device))
    req.max_new_tokens[:slots_cap].fill_(64)
    req.generated_tokens[:slots_cap].zero_()
    req.eos_count[:slots_cap].fill_(1)
    req.eos_token_ids[:slots_cap, 0] = 1
    req.parameters[:slots_cap, 0] = 1.05
    req.parameters[:slots_cap, 1] = 0.95
    req.parameters[:slots_cap, 2] = 0.0
    req.parameters[:slots_cap, 3] = 1.08
    req.parameters[:slots_cap, 4] = 0.10
    req.parameters[:slots_cap, 5] = 0.04
    req.top_k[:slots_cap].fill_(vocab)
    req.grammar_enabled[:slots_cap].zero_()
    req.histogram[:slots_cap].zero_()
    req.histogram[:slots_cap, 17] = 2
    req.histogram[:slots_cap, 42] = 1


@unittest.skipUnless(_has_cuda_test_env(), "FLARE_RUN_CUDA_TESTS=1 and CUDA + torch required")
class CompactChunkedVerifyCudaTests(unittest.TestCase):
    """Compact SM12x CUDA parity tests (< 100 MiB host RAM, zero external weights/goldens)."""

    def test_compact_chunked_verify_bit_exact_vs_monolithic_and_cross_chunk_dup_cuda(self) -> None:
        from b12x.preparation import PreparationSession
        from hyperflare_recipes.components.compact_chunked_verify import (
            allocate_compact_chunk_buffers,
            copy_acceptance_chunk,
            slice_compact_verify_chunk,
        )
        from hyperflare_recipes.components.paged_batch import Metadata
        from hyperflare_recipes.components.speculation import (
            MARKOV_SCALE_BLOCK,
            PreparedSpeculativeDistributions,
            PreparedSpeculativeStateCommit,
            PreparedStochasticVerification,
            SpeculativeAcceptance,
            SpeculativeRngState,
            _live as _speculation_live,
        )
        from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
        from hyperflare_recipes.components.vocabulary_logprobs import PreparedStagedLogprobs
        from ignition.components.completion import (
            CompletionOutputs,
            LOGPROB_PAIR_FIELDS,
            VECTOR_TOKENS_FIELD,
        )
        from ignition.components.sampling import DeviceRequestState

        device = torch.device("cuda:0")
        batch, width, tokens, vocab, hidden_dim = 16, 6, 64, 512, 256
        cb, cr = 4, 24
        prob_drafts = 3  # Exercise SA-style point-mass suffix tail (< width - 1) + block-scaled BF16 drafts!
        scale_blocks = (vocab + MARKOV_SCALE_BLOCK - 1) // MARKOV_SCALE_BLOCK
        slots_cap = 24
        gen = torch.Generator(device="cpu").manual_seed(62031)

        # Exact dyadic quarter-integer BF16 inputs guarantee 0-ULP identical FP32 dot products
        # across monolithic M=64, chunked M=24 PreparedVocabularyProjection (bf16_gemv),
        # and _finalize_staged_logprobs tiled H=256 fallback matvec.
        hidden = (torch.randint(-4, 5, (tokens, hidden_dim), generator=gen).to(dtype=torch.bfloat16) * 0.25).to(device)
        head_weight = (torch.randint(-4, 5, (vocab, hidden_dim), generator=gen).to(dtype=torch.bfloat16) * 0.25).to(device)
        full_logits_ref = torch.matmul(hidden.float(), head_weight.float().T).contiguous()

        # Variable per-request lengths with an empty tail chunk (chunk 3: rows 12..15).
        lengths_list = [6, 3, 5, 2, 4, 1, 6, 2, 4, 5, 0, 3, 0, 0, 0, 0]
        lengths = torch.tensor(lengths_list, dtype=torch.int32, device=device)
        starts = torch.full((batch,), 24, dtype=torch.int64, device=device)
        states = torch.arange(batch, dtype=torch.int64, device=device)
        pages = torch.zeros((batch, 2), dtype=torch.int32, device=device)
        candidates = torch.randint(4, vocab - 4, (batch, width), generator=gen, dtype=torch.int64).to(device)
        drafts = candidates[:, 1:].contiguous()
        live_rows = torch.tensor([12], dtype=torch.int32, device=device)
        metadata = Metadata.pack(
            starts, lengths, states, pages, candidates, live_rows,
            token_capacity=tokens, sample_count=batch * width, max_query_tokens=width,
        )

        # Construct block-scaled BF16 draft probabilities for the first prob_drafts positions.
        raw_draft_p = torch.softmax(
            torch.randn((batch, prob_drafts, vocab), generator=gen).to(device=device) * 1.3, dim=-1
        )
        draft_scales = raw_draft_p.view(batch, prob_drafts, scale_blocks, MARKOV_SCALE_BLOCK).amax(dim=-1).clamp_min(1e-30)
        draft_probs_bf16 = (
            raw_draft_p / draft_scales.repeat_interleave(MARKOV_SCALE_BLOCK, dim=-1)[..., :vocab]
        ).to(torch.bfloat16).contiguous()
        draft_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device)

        # Exact two-row cross-chunk duplicate slot: unused slot 19 shared ONLY by
        # row 1 (chunk 0) and row 8 (chunk 2), while row 7 keeps unique slot 7, and
        # row 5 is permuted to slot 18 (slot != row) to exercise slot-vs-row indexing.
        dup_slot = 19
        permuted_slot = 18
        slots = torch.arange(batch, dtype=torch.int32, device=device)
        slots[1] = dup_slot
        slots[8] = dup_slot
        slots[5] = permuted_slot
        frame = torch.zeros((1,), dtype=torch.int32, device=device)
        sequence = torch.ones((1,), dtype=torch.int64, device=device)
        nondup_emitted_rows = (0, 2, 3, 4, 5, 6, 7, 9, 11)

        def configure_pending_and_logprobs(req, comp):
            # Initialize req.pending_token[slot] = candidates[row, 0] for every non-duplicate
            # active row so commit() validates pending_token == candidates[:, 0] and emits
            # tokens, advances rng.target_offset, and publishes non-zero logprobs.
            req.pending_token[:slots_cap].zero_()
            for r in nondup_emitted_rows:
                s = int(slots[r].item())
                req.pending_token[s] = candidates[r, 0]
            # Also match dup_slot to row 1's candidate so duplicate rejection is proven independent
            # of pending_token mismatch.
            req.pending_token[dup_slot] = candidates[1, 0]
            comp.records.zero_()
            comp.logprobs.zero_()
            comp.requested.zero_()
            comp.token_id_counts.zero_()
            # Mix top-20 logprobs (row 0 -> slot 0, row 9 -> slot 9) and queried token_ids
            # on permuted row 5 -> slot 18 (slot != row).
            comp.requested[0] = 1
            comp.requested[permuted_slot] = 1
            comp.requested[9] = 1
            comp.token_id_counts[permuted_slot] = 2
            comp.token_ids[permuted_slot, 0] = 11
            comp.token_ids[permuted_slot, 1] = vocab - 17

        def make_env():
            req = DeviceRequestState.allocate(device, capacity=slots_cap, vocab_size=vocab)
            _configure_synthetic_requests(req, slots_cap=slots_cap, vocab=vocab)
            rng = SpeculativeRngState.allocate(device, capacity=slots_cap)
            rng.generation[:slots_cap].copy_(req.generation[:slots_cap])
            rng.target_offset[:slots_cap].fill_(16)
            comp = CompletionOutputs.allocate((2, slots_cap, VECTOR_TOKENS_FIELD + width), device=device)
            configure_pending_and_logprobs(req, comp)
            gens = req.generation[slots.long()].clone()
            return req, rng, comp, gens

        # Prepare real PreparedVocabularyProjection heads (monolithic M=64 vs chunked M=24 with live_tokens_gating).
        # Keep the PreparationSession open across all prepared-head calls and graph replay so plan handles stay live.
        chunk_bufs = allocate_compact_chunk_buffers(
            chunk_batch=cb, width=width, chunk_rows=cr,
            hidden_dim=hidden_dim, hidden_dtype=hidden.dtype, device=device,
        )
        m_logits_ex = torch.empty((tokens, vocab), dtype=torch.float32, device=device)
        chunk_logits_ex = torch.empty((cr, vocab), dtype=torch.float32, device=device)
        with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
            m_head = PreparedVocabularyProjection(
                hidden, head_weight, m_logits_ex, m_logits_ex,
                runtime=None, coordinator=None, session=session,
                name="b6203_mono_head", gather=False,
            )
            c_head = PreparedVocabularyProjection(
                chunk_bufs["hidden"], head_weight, chunk_logits_ex, chunk_logits_ex,
                runtime=None, coordinator=None, session=session,
                name="b6203_chunk_head", gather=False,
                live_tokens_gating=True, benchmark_live_tokens=16,
            )
            m_head.functional(session=session, dynamic_indices=False)
            c_head.functional(session=session, dynamic_indices=False)

            # 1. Monolithic in-place compact baseline using prepared head projection.
            req_m, rng_m, comp_m, gens_m = make_env()
            m_target = PreparedSpeculativeDistributions(
                full_logits_ref.clone(), req_m, slots, gens_m, live_rows, drafts,
                token_limits=lengths, filter_batch=16,
                compact_batch=batch, compact_width=width,
                token_requests=metadata.requests, query_start_loc=metadata.query_start_loc,
                sample_indices=metadata.sample_indices, sample_limits=metadata.lengths,
                inplace_probabilities=True,
            )
            m_verify = PreparedStochasticVerification(
                draft_probs_bf16, drafts, full_logits_ref.clone(), req_m, slots, gens_m, live_rows,
                rng=rng_m, draft_valid=draft_valid, target_valid=m_target.valid,
                token_limits=lengths, consume_inputs=True,
                sample_indices=metadata.sample_indices, sample_limits=metadata.lengths,
                draft_block_scales=draft_scales, probabilistic_drafts=prob_drafts,
                trusted_draft_probabilities=True, trusted_target_probabilities=True,
            )
            m_lp = PreparedStagedLogprobs(
                comp_m, slots, gens_m, live_rows, frame,
                batch=batch, width=width, vocabulary=vocab,
                compact_rows=tokens, hidden_dim=hidden_dim,
            )
            m_commit = PreparedSpeculativeStateCommit(
                req_m, m_verify.output, candidates, slots, gens_m, live_rows,
                comp_m, frame, sequence, rng=rng_m, draft_context_lag=0,
                token_limits=lengths, external_logprobs=True,
            )
            m_target.prepare()
            m_verify.prepare()
            m_commit.prepare()
            m_target.functional(session=None)
            m_verify.functional(session=None)
            m_commit.functional(session=None)
            m_lp.functional(session=None)

            def reset_env(req, rng, comp):
                _configure_synthetic_requests(req, slots_cap=slots_cap, vocab=vocab)
                rng.generation[:slots_cap].copy_(req.generation[:slots_cap])
                rng.target_offset[:slots_cap].fill_(16)
                configure_pending_and_logprobs(req, comp)

            # Reset mutable state in-place after prepare() so all prepared handles stay bound.
            reset_env(req_m, rng_m, comp_m)

            m_logits_buf = torch.empty((tokens, vocab), dtype=torch.float32, device=device)
            m_head.projection(hidden, output=m_logits_buf)
            self.assertTrue(torch.equal(m_logits_buf, full_logits_ref))
            m_staged, m_lse, m_dl = m_lp.allocate_staging(device)
            m_lp_scratch = m_lp.allocate_chunk_scratch(device)
            m_lp.stage_compact(m_logits_buf, drafts, metadata.sample_indices, m_staged, m_lse, m_dl, m_lp_scratch)
            m_t_scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in m_target.layout.items()}
            m_v_scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in m_verify.layout.items()}
            m_target.run(
                m_t_scratch, m_logits_buf, candidates=drafts,
                token_requests=metadata.requests, query_start_loc=metadata.query_start_loc,
                sample_indices=metadata.sample_indices, sample_limits=metadata.lengths,
                probabilities_out=m_logits_buf, token_limits=lengths,
            )
            m_acc = m_verify.run(
                m_v_scratch, draft_probs_bf16, m_logits_buf, m_t_scratch["valid"],
                disjoint=True, drafts=drafts, draft_valid=draft_valid,
                sample_indices=metadata.sample_indices, sample_limits=metadata.lengths,
                consume_inputs=True, token_limits=lengths, draft_block_scales=draft_scales,
            )
            m_commit(None, acceptance=m_acc, inputs=candidates, token_limits=lengths)
            m_lp.finalize(
                m_staged, gate=m_lp_scratch[3], lse_out=m_lse, drafts=drafts,
                draft_logits_out=m_dl, hidden=hidden, head_weight=head_weight,
                sample_indices=metadata.sample_indices,
            )
            torch.cuda.synchronize()

            # Verify exact 2-row cross-chunk duplicate failure, unique row 7 live, and positive emissions.
            self.assertFalse(m_acc.valid[1].item())
            self.assertFalse(m_acc.valid[8].item())
            self.assertTrue(m_acc.valid[7].item())
            for r in nondup_emitted_rows:
                s = int(slots[r].item())
                self.assertTrue(m_acc.valid[r].item(), f"row {r} should be valid")
                self.assertGreaterEqual(int(m_acc.proposed_count[r].item()), 1)
                self.assertGreaterEqual(int(req_m.generated_tokens[s].item()), 1, f"slot {s} did not emit")
                self.assertGreater(int(rng_m.target_offset[s].item()), 16, f"slot {s} RNG offset did not advance")
            # Requested logprobs (top20 slots 0, 9 and permuted queried-ID slot 18) must be published & non-zero.
            for req_slot in (0, permuted_slot, 9):
                self.assertGreater(int(comp_m.logprobs[0, req_slot, 0].abs().sum().item()), 0)
            # Verify chosen token and queried token IDs/logprobs on permuted slot 18 (row 5).
            self.assertEqual(int(comp_m.logprobs[0, permuted_slot, 0, 0].item()), int(m_acc.token_ids[5, 0].item()))
            self.assertEqual(int(comp_m.logprobs[0, permuted_slot, 0, LOGPROB_PAIR_FIELDS].item()), 11)
            self.assertEqual(int(comp_m.logprobs[0, permuted_slot, 0, 2 * LOGPROB_PAIR_FIELDS].item()), vocab - 17)
            for lp_col in (1, LOGPROB_PAIR_FIELDS + 1, 2 * LOGPROB_PAIR_FIELDS + 1):
                lp_val = comp_m.logprobs[0, permuted_slot, 0, lp_col].view(torch.float32).item()
                self.assertTrue(
                    math.isfinite(lp_val) and lp_val <= 0.0,
                    f"invalid logprob at col {lp_col}: {lp_val}",
                )

            # 2. Compact-chunked in-place path with real PreparedVocabularyProjection + CUDA Graph capture & replay.
            req_c, rng_c, comp_c, gens_c = make_env()
            c_target = PreparedSpeculativeDistributions(
                chunk_logits_ex.clone(), req_c, slots[:cb], gens_c[:cb], live_rows, drafts[:cb],
                token_limits=lengths[:cb], filter_batch=16,
                compact_batch=cb, compact_width=width,
                token_requests=metadata.requests[:cr], query_start_loc=metadata.query_start_loc[:cb + 1],
                sample_indices=metadata.sample_indices[:cb * width], sample_limits=metadata.lengths[:cb],
                inplace_probabilities=True,
            )
            c_verify = PreparedStochasticVerification(
                draft_probs_bf16[:cb], drafts[:cb], c_target.probabilities,
                req_c, slots[:cb], gens_c[:cb], live_rows,
                rng=rng_c, draft_valid=draft_valid[:cb], target_valid=c_target.valid,
                token_limits=lengths[:cb], consume_inputs=True,
                sample_indices=metadata.sample_indices[:cb * width], sample_limits=metadata.lengths[:cb],
                draft_block_scales=draft_scales[:cb], probabilistic_drafts=prob_drafts,
                trusted_draft_probabilities=True, trusted_target_probabilities=True,
            )
            c_lp = PreparedStagedLogprobs(
                comp_c, slots, gens_c, live_rows, frame,
                batch=batch, width=width, vocabulary=vocab,
                chunk_batch=cb, compact_rows=tokens, chunk_compact_rows=cr, hidden_dim=hidden_dim,
            )
            c_commit = PreparedSpeculativeStateCommit(
                req_c, SpeculativeAcceptance.allocate(batch, width, device),
                candidates, slots, gens_c, live_rows,
                comp_c, frame, sequence, rng=rng_c, draft_context_lag=0,
                token_limits=lengths, external_logprobs=True,
            )
            c_target.prepare()
            c_verify.prepare()
            c_commit.prepare()
            c_target.functional(session=None, dynamic_inputs=True)
            c_verify.functional(session=None, dynamic_inputs=True)
            c_commit.functional(session=None)
            c_lp.functional(session=None)

            chunk_logits = torch.empty((cr, vocab), dtype=torch.float32, device=device)
            c_t_scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in c_target.layout.items()}
            c_v_scratch = {n: torch.empty(sh, dtype=dt, device=device) for n, (sh, dt) in c_verify.layout.items()}
            c_acc = SpeculativeAcceptance.allocate(batch, width, device)
            c_staged, c_lse, c_dl = c_lp.allocate_staging(device)
            c_lp_scratch = c_lp.allocate_chunk_scratch(device)
            recorded_chunk_live = torch.zeros((batch // cb,), dtype=torch.int32, device=device)

            def run_chunked():
                _, full_live = _speculation_live(req_c, slots, gens_c, live_rows, torch.arange(batch, device=device))
                for idx, b0 in enumerate(range(0, batch, cb)):
                    b1 = b0 + cb
                    slice_compact_verify_chunk(
                        hidden=hidden,
                        query_start_loc=metadata.query_start_loc,
                        token_requests=metadata.requests,
                        sample_indices=metadata.sample_indices,
                        full_slots=slots,
                        full_live_mask=full_live,
                        full_live_rows=live_rows,
                        b0=b0,
                        batch=batch,
                        chunk_batch=cb,
                        width=width,
                        token_capacity=tokens,
                        chunk_rows=cr,
                        buffers=chunk_bufs,
                        zero_tail=False,
                    )
                    recorded_chunk_live[idx:idx + 1].copy_(chunk_bufs["live_tokens"])
                    c_head.projection(chunk_bufs["hidden"], output=chunk_logits, live_tokens=chunk_bufs["live_tokens"])
                    c_lp.stage_compact_chunk(
                        chunk_logits, drafts, chunk_bufs["sample_indices"], b0,
                        c_staged, c_lse, c_dl, c_lp_scratch,
                    )
                    c_target.run(
                        c_t_scratch, chunk_logits,
                        candidates=drafts[b0:b1],
                        slots=chunk_bufs["slots"],
                        generations=gens_c[b0:b1],
                        live_rows=chunk_bufs["live_rows"],
                        token_limits=lengths[b0:b1],
                        token_requests=chunk_bufs["token_requests"],
                        query_start_loc=chunk_bufs["query_start_loc"],
                        sample_indices=chunk_bufs["sample_indices"],
                        sample_limits=metadata.lengths[b0:b1],
                        probabilities_out=chunk_logits,
                    )
                    acc_slice = c_verify.run(
                        c_v_scratch, draft_probs_bf16[b0:b1], chunk_logits, c_t_scratch["valid"],
                        disjoint=True, drafts=drafts[b0:b1], draft_valid=draft_valid[b0:b1],
                        slots=chunk_bufs["slots"], generations=gens_c[b0:b1],
                        live_rows=chunk_bufs["live_rows"], token_limits=lengths[b0:b1],
                        sample_indices=chunk_bufs["sample_indices"], sample_limits=metadata.lengths[b0:b1],
                        consume_inputs=True, draft_block_scales=draft_scales[b0:b1],
                    )
                    copy_acceptance_chunk(c_acc, acc_slice, b0, cb)
                c_commit(None, acceptance=c_acc, inputs=candidates, token_limits=lengths)
                c_lp.finalize(
                    c_staged, gate=c_lp_scratch[3], lse_out=c_lse, drafts=drafts,
                    draft_logits_out=c_dl, hidden=hidden, head_weight=head_weight,
                    sample_indices=metadata.sample_indices,
                )

            # Warmup before CUDA graph capture.
            reset_env(req_c, rng_c, comp_c)
            run_chunked()
            torch.cuda.synchronize()

            # Capture & replay in CUDA Graph under session.capture() (forbids kernel resolution in graph).
            reset_env(req_c, rng_c, comp_c)
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                run_chunked()
            reset_env(req_c, rng_c, comp_c)
            c_acc.token_ids.fill_(-99)
            c_acc.valid.zero_()
            recorded_chunk_live.zero_()
            # Poison the reusable hidden chunk tail with NaNs: zero_tail=False must
            # leave it untouched and downstream compact verify must never read it.
            chunk_bufs["hidden"].fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()

            # Verify exact logical per-chunk live-row conservation + empty tail chunk.
            self.assertEqual(recorded_chunk_live.tolist(), [16, 13, 12, 0])
            self.assertEqual(int(recorded_chunk_live.sum().item()), sum(lengths_list))

            # Verify 0-ULP bit-exact parity on all 7 acceptance tensors, post-commit state, RNG, records, and logprobs.
            self.assertTrue(torch.equal(c_acc.valid, m_acc.valid))
            self.assertTrue(torch.equal(c_acc.token_ids, m_acc.token_ids))
            self.assertTrue(torch.equal(c_acc.accepted_drafts, m_acc.accepted_drafts))
            self.assertTrue(torch.equal(c_acc.proposed_count, m_acc.proposed_count))
            self.assertTrue(torch.equal(c_acc.offered_drafts, m_acc.offered_drafts))
            self.assertTrue(torch.equal(c_acc.rng_increment, m_acc.rng_increment))
            self.assertTrue(torch.equal(c_acc.survival, m_acc.survival))
            self.assertTrue(torch.equal(comp_c.records, comp_m.records))
            self.assertTrue(torch.equal(comp_c.logprobs, comp_m.logprobs))
            self.assertTrue(torch.equal(rng_c.target_offset, rng_m.target_offset))
            self.assertTrue(torch.equal(req_c.generated_tokens, req_m.generated_tokens))
            self.assertTrue(torch.equal(req_c.pending_token, req_m.pending_token))
            self.assertFalse(bool(torch.isnan(c_acc.token_ids.float()).any().item()))
            self.assertFalse(bool(torch.isnan(comp_c.logprobs).any().item()))
            # Verify exact 2-row cross-chunk duplicate failed closed while row 7 & permuted slot 18 stayed live.
            self.assertFalse(c_acc.valid[1].item())
            self.assertFalse(c_acc.valid[8].item())
            self.assertTrue(c_acc.valid[7].item())
            self.assertTrue(c_acc.valid[5].item())
            self.assertGreater(int(comp_c.logprobs[0, permuted_slot, 0].abs().sum().item()), 0)
            self.assertEqual(int(comp_c.logprobs[0, permuted_slot, 0, 0].item()), int(c_acc.token_ids[5, 0].item()))
            self.assertEqual(int(comp_c.logprobs[0, permuted_slot, 0, LOGPROB_PAIR_FIELDS].item()), 11)
            self.assertEqual(int(comp_c.logprobs[0, permuted_slot, 0, 2 * LOGPROB_PAIR_FIELDS].item()), vocab - 17)
            graph.reset()

    def test_compact_chunked_verify_oob_live_rows_and_overflow_fail_closed_cuda(self) -> None:
        from hyperflare_recipes.components.compact_chunked_verify import (
            allocate_compact_chunk_buffers,
            slice_compact_verify_chunk,
        )

        device = torch.device("cuda:0")
        batch, width, tokens, hidden_dim = 16, 6, 32, 64
        cb, cr = 4, 24
        hidden = torch.ones((tokens, hidden_dim), dtype=torch.bfloat16, device=device)
        bufs = allocate_compact_chunk_buffers(
            chunk_batch=cb, width=width, chunk_rows=cr,
            hidden_dim=hidden_dim, hidden_dtype=hidden.dtype, device=device,
        )
        # Overflow query_start_loc exceeding token_capacity=32 + negative/OOB live_rows.
        qsl = torch.tensor([0, 12, 24, 36, 48] + [48] * (batch - 4), dtype=torch.int32, device=device)
        tok_req = torch.arange(tokens, dtype=torch.int64, device=device) % batch
        sample_indices = torch.arange(batch * width, dtype=torch.int64, device=device)
        full_slots = torch.arange(batch, dtype=torch.int32, device=device)
        all_false = torch.zeros((batch,), dtype=torch.bool, device=device)

        for bad_live in (-1, batch + 1):
            live_rows = torch.tensor([bad_live], dtype=torch.int32, device=device)
            slice_compact_verify_chunk(
                hidden=hidden,
                query_start_loc=qsl,
                token_requests=tok_req,
                sample_indices=sample_indices,
                full_slots=full_slots,
                full_live_mask=all_false,
                full_live_rows=live_rows,
                b0=0,
                batch=batch,
                chunk_batch=cb,
                width=width,
                token_capacity=tokens,
                chunk_rows=cr,
                buffers=bufs,
            )
            torch.cuda.synchronize()
            self.assertEqual(int(bufs["live_rows"].item()), 0)
            self.assertTrue(bufs["slots"].eq(-1).all().item())
            self.assertEqual(int(bufs["live_tokens"].item()), cr)
            self.assertEqual(int(bufs["query_start_loc"][-1].item()), cr)
            self.assertLessEqual(int(bufs["sample_indices"].max().item()), cr - 1)

    def test_slice_compact_verify_chunk_zero_tail_nan_isolation_cuda(self) -> None:
        from hyperflare_recipes.components.compact_chunked_verify import (
            allocate_compact_chunk_buffers,
            slice_compact_verify_chunk,
        )

        device = torch.device("cuda:0")
        batch, width, tokens, hidden_dim = 8, 2, 16, 32
        cb, cr, n_chunk = 4, 8, 3
        hidden = torch.arange(tokens * hidden_dim, dtype=torch.float32, device=device).to(
            torch.bfloat16
        ).view(tokens, hidden_dim)
        qsl = torch.tensor([0, 2, 3, 3, 3, 3, 3, 3, 3], dtype=torch.int32, device=device)
        tok_req = torch.tensor([0, 0, 1, -1, -1, -1, -1, -1,
                                -1, -1, -1, -1, -1, -1, -1, -1], dtype=torch.int64, device=device)
        sample_indices = torch.tensor([0, 1, 2, 2, 2, 2, 2, 2,
                                       2, 2, 2, 2, 2, 2, 2, 2], dtype=torch.int64, device=device)
        full_slots = torch.arange(batch, dtype=torch.int32, device=device)
        full_live_mask = torch.tensor([True, True, True, True, False, False, False, False], device=device)
        live_rows = torch.tensor([3], dtype=torch.int32, device=device)
        bufs = allocate_compact_chunk_buffers(
            chunk_batch=cb, width=width, chunk_rows=cr,
            hidden_dim=hidden_dim, hidden_dtype=hidden.dtype, device=device,
        )

        bufs["hidden"].fill_(float("nan"))
        slice_compact_verify_chunk(
            hidden=hidden, query_start_loc=qsl, token_requests=tok_req,
            sample_indices=sample_indices, full_slots=full_slots,
            full_live_mask=full_live_mask, full_live_rows=live_rows,
            b0=0, batch=batch, chunk_batch=cb, width=width,
            token_capacity=tokens, chunk_rows=cr, buffers=bufs,
            zero_tail=False,
        )
        torch.cuda.synchronize()
        self.assertEqual(int(bufs["live_tokens"].item()), n_chunk)
        self.assertTrue(torch.equal(bufs["hidden"][:n_chunk], hidden[:n_chunk]))
        self.assertTrue(bool(torch.isnan(bufs["hidden"][n_chunk:]).all().item()))

        bufs["hidden"].fill_(float("nan"))
        slice_compact_verify_chunk(
            hidden=hidden, query_start_loc=qsl, token_requests=tok_req,
            sample_indices=sample_indices, full_slots=full_slots,
            full_live_mask=full_live_mask, full_live_rows=live_rows,
            b0=0, batch=batch, chunk_batch=cb, width=width,
            token_capacity=tokens, chunk_rows=cr, buffers=bufs,
            zero_tail=True,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(bufs["hidden"][:n_chunk], hidden[:n_chunk]))
        self.assertTrue(bufs["hidden"][n_chunk:].eq(0).all().item())


if __name__ == "__main__":
    unittest.main()

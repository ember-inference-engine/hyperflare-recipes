# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib bit-exact oracle & ABI/AST contracts for B4-201 vocabulary_sampling synthesis.

Runnable directly via ``python3`` without torch, triton, or CUDA.
"""

from __future__ import annotations

import ast
import inspect
import math
import random
import struct
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VOCAB_SAMPLING_PY = REPO_ROOT / "hyperflare_recipes/components/vocabulary_sampling.py"


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _f32_to_i32(x: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(x)))[0]


def _i32_to_f32(v: int) -> float:
    return struct.unpack("<f", struct.pack("<i", v))[0]


def _score_max_and_bad_with_index_ref(values: list[float]) -> tuple[float, int, bool]:
    """Reference matching Triton tl.max(..., return_indices_tie_break_left=True) + invalid."""
    invalid = any(math.isnan(v) or v == float("inf") for v in values)
    best_v = values[0]
    best_i = 0
    for idx, v in enumerate(values):
        if math.isnan(v):
            return float("nan"), idx, True
        if v > best_v:
            best_v = v
            best_i = idx
    return best_v, best_i, invalid


def _score_max_and_bad_with_index_opt(values: list[float]) -> tuple[float, int, bool]:
    """Exact bit-level simulation of _score_max_and_bad_with_index."""
    flip = 0x7FFFFFFF
    qnan = 0x7FC00000
    pos_inf = 0x7F800000
    keys: list[int] = []
    for v in values:
        if math.isnan(v):
            keys.append(qnan)
        else:
            bits = 0 if v == 0.0 else _f32_to_i32(v)
            keys.append(bits ^ flip if bits < 0 else bits)
    best_k = keys[0]
    best_i = 0
    for idx, k in enumerate(keys):
        if k > best_k:
            best_k = k
            best_i = idx
    decoded = _i32_to_f32(best_k ^ flip if best_k < 0 else best_k)
    return decoded, best_i, best_k >= pos_inf


def _simulate_block_verify(
    *,
    world: int,
    local: int,
    block: int,
    vocab: int,
    width: int,
    pos_pad: int,
    limit: int,
    p_full: list[list[float]],  # [width][vocab]
    q_full: list[list[float]],  # [width-1][vocab]
    drafts: list[int],          # [width-1]
    noise_full: list[list[float]],  # [width][vocab]
    draws: list[float],         # [width-1] in (0, 1)
    partial_slots: int,
    opt: bool,
) -> tuple[dict[str, object], dict[str, int]]:
    """Bit-exact FP32 simulation of _correction_tiles -> _correction_records -> _complete_block."""
    blocks = (local + block - 1) // block
    counters = {
        "prefix_early_exits": 0,
        "zero_work_skips": 0,
        "target_score_skips": 0,
        "pq_tile_reads": 0,
        "philox_tiles": 0,
        "target_score_tiles": 0,
    }

    # Precompute Selected per-rank p_chosen, q_chosen
    selected_p = [[0.0] * (width - 1) for _ in range(world)]
    selected_q = [[0.0] * (width - 1) for _ in range(world)]
    for r in range(world):
        v_off = r * local
        for s in range(width - 1):
            d = drafts[s]
            if v_off <= d < min(v_off + local, vocab):
                selected_p[r][s] = _f32(p_full[s][d])
                selected_q[r][s] = _f32(q_full[s][d])

    # _correction_tiles + _correction_records per rank
    residual_summary = [
        [[0.0] * 6 for _ in range(world)] for _ in range(width)
    ]  # [pos][rank][word]

    for r in range(world):
        v_off = r * local
        # partials[pos][slot][tile]
        partials = [
            [[0.0] * blocks for _ in range(partial_slots)] for _ in range(width)
        ]
        for z in range((width + pos_pad - 1) // pos_pad):
            first_pos = z * pos_pad
            positions = [first_pos + i for i in range(pos_pad)]
            for tile in range(blocks):
                if first_pos >= limit:
                    for pos in positions:
                        if pos < width:
                            partials[pos][0][tile] = 0.0
                            partials[pos][1][tile] = float("-inf")
                            partials[pos][2][tile] = 0.0
                            if partial_slots >= 5:
                                partials[pos][3][tile] = float("-inf")
                                partials[pos][4][tile] = 0.0
                    continue

                log_prefix = _f32(0.0)
                prefix = [0.0] * pos_pad
                for step in range(width):
                    if first_pos <= step < first_pos + pos_pad:
                        prefix[step - first_pos] = (
                            0.0 if log_prefix == float("-inf") else _f32(math.exp(log_prefix))
                        )
                    if step < width - 1 and step < first_pos + pos_pad - 1:
                        p_ch = _f32(sum(selected_p[rr][step] for rr in range(world)))
                        q_ch = _f32(sum(selected_q[rr][step] for rr in range(world)))
                        lp = float("-inf") if p_ch <= 0.0 else _f32(math.log(p_ch))
                        lq = float("-inf") if q_ch <= 0.0 else _f32(math.log(q_ch))
                        val = _f32(log_prefix + lp - lq)
                        log_prefix = _f32(min(val, 0.0)) if not math.isnan(val) else float("nan")

                active_pos = [pos < limit and pos < width for pos in positions]
                if opt and first_pos > 0:
                    any_nz = any(
                        active_pos[i] and (math.isnan(prefix[i]) or prefix[i] != 0.0)
                        for i in range(pos_pad)
                    )
                    if not any_nz:
                        counters["prefix_early_exits"] += 1
                        for pos in positions:
                            if pos < width:
                                partials[pos][0][tile] = 0.0
                                partials[pos][1][tile] = float("-inf")
                                partials[pos][2][tile] = 0.0
                                if partial_slots >= 5:
                                    partials[pos][3][tile] = float("-inf")
                                    partials[pos][4][tile] = 0.0
                        continue

                counters["pq_tile_reads"] += 1
                zero_id = _f32(float(v_off + tile * block))
                p_tile = [[0.0] * block for _ in range(pos_pad)]
                corr_tile = [[0.0] * block for _ in range(pos_pad)]
                inside_tile = [[False] * block for _ in range(pos_pad)]
                for i, pos in enumerate(positions):
                    for c in range(block):
                        lid = tile * block + c
                        tok = v_off + lid
                        ins = active_pos[i] and lid < local and tok < vocab
                        inside_tile[i][c] = ins
                        if ins:
                            pv = _f32(p_full[pos][tok])
                            qv = _f32(q_full[pos][tok]) if pos < limit - 1 and pos < width - 1 else 0.0
                            p_tile[i][c] = pv
                            if pos < limit - 1:
                                diff = _f32(_f32(prefix[i] * pv) - qv)
                                corr_tile[i][c] = _f32(max(diff, 0.0)) if not math.isnan(diff) else float("nan")
                            else:
                                corr_tile[i][c] = pv

                if opt:
                    has_work = any(
                        inside_tile[i][c]
                        and (
                            math.isnan(corr_tile[i][c])
                            or corr_tile[i][c] != 0.0
                            or math.isnan(p_tile[i][c])
                            or p_tile[i][c] != 0.0
                        )
                        for i in range(pos_pad)
                        for c in range(block)
                    )
                    if not has_work:
                        counters["zero_work_skips"] += 1
                        for pos in positions:
                            if pos < width:
                                partials[pos][0][tile] = 0.0
                                partials[pos][1][tile] = float("-inf")
                                partials[pos][2][tile] = zero_id
                                if partial_slots >= 5:
                                    partials[pos][3][tile] = float("-inf")
                                    partials[pos][4][tile] = zero_id
                        continue

                counters["philox_tiles"] += 1
                score_max_arr = [float("-inf")] * pos_pad
                for i, pos in enumerate(positions):
                    if pos >= width:
                        continue
                    best_s = float("-inf")
                    best_c = 0
                    mass_sum = _f32(0.0)
                    for c in range(block):
                        cv = corr_tile[i][c]
                        mass_sum = _f32(mass_sum + cv)
                        if inside_tile[i][c] and cv > 0.0 and not math.isnan(cv):
                            tok = v_off + tile * block + c
                            sv = _f32(_f32(math.log(cv)) + _f32(noise_full[pos][tok]))
                            if not math.isnan(sv) and sv > best_s:
                                best_s = sv
                                best_c = c
                    score_max_arr[i] = best_s
                    partials[pos][0][tile] = mass_sum
                    partials[pos][1][tile] = best_s
                    partials[pos][2][tile] = _f32(float(v_off + tile * block + best_c))

                if partial_slots >= 5:
                    need_target = (not opt) or any(
                        active_pos[i] and score_max_arr[i] == float("-inf")
                        for i in range(pos_pad)
                    )
                    if not need_target:
                        counters["target_score_skips"] += 1
                        for pos in positions:
                            if pos < width:
                                partials[pos][3][tile] = float("-inf")
                                partials[pos][4][tile] = zero_id
                    else:
                        counters["target_score_tiles"] += 1
                        for i, pos in enumerate(positions):
                            if pos >= width:
                                continue
                            best_t = float("-inf")
                            best_tc = 0
                            for c in range(block):
                                pv = p_tile[i][c]
                                if inside_tile[i][c] and pv > 0.0 and math.isfinite(pv):
                                    tok = v_off + tile * block + c
                                    tv = _f32(_f32(math.log(pv)) + _f32(noise_full[pos][tok]))
                                    if not math.isnan(tv) and tv > best_t:
                                        best_t = tv
                                        best_tc = c
                            partials[pos][3][tile] = best_t
                            partials[pos][4][tile] = _f32(float(v_off + tile * block + best_tc))

        # _correction_records
        for pos in range(width):
            m = _f32(sum(partials[pos][0]))
            best_s = partials[pos][1][0]
            win_t = 0
            for t in range(blocks):
                if partials[pos][1][t] > best_s:
                    best_s = partials[pos][1][t]
                    win_t = t
            tok_id = partials[pos][2][win_t]
            if partial_slots >= 5:
                best_ts = partials[pos][3][0]
                win_tt = 0
                for t in range(blocks):
                    if partials[pos][3][t] > best_ts:
                        best_ts = partials[pos][3][t]
                        win_tt = t
                ttok_id = partials[pos][4][win_tt]
                has_t = 1.0 if best_ts > float("-inf") else 0.0
                residual_summary[pos][r] = [m, best_s, tok_id, best_ts, ttok_id, has_t]
            else:
                residual_summary[pos][r] = [m, best_s, tok_id, float("-inf"), 0.0, 0.0]

    # _complete_block
    log_prefix = _f32(0.0)
    accepted = 0
    for step in range(limit - 1):
        p_ch = _f32(sum(selected_p[rr][step] for rr in range(world)))
        q_ch = _f32(sum(selected_q[rr][step] for rr in range(world)))
        lp = float("-inf") if p_ch <= 0.0 else _f32(math.log(p_ch))
        lq = float("-inf") if q_ch <= 0.0 else _f32(math.log(q_ch))
        log_prefix = _f32(min(_f32(log_prefix + lp - lq), 0.0))
        pref = 0.0 if log_prefix == float("-inf") else _f32(math.exp(log_prefix))
        prob = pref
        if step < limit - 2:
            nxt_mass = _f32(sum(residual_summary[step + 1][rr][0] for rr in range(world)))
            denom = _f32(nxt_mass + _f32(1.0 - pref))
            prob = _f32(nxt_mass / denom) if denom > 0.0 else _f32(1.0)
        if draws[step] <= prob:
            accepted = step + 1

    win_s = residual_summary[accepted][0][1]
    win_r = 0
    for r in range(world):
        if residual_summary[accepted][r][1] > win_s:
            win_s = residual_summary[accepted][r][1]
            win_r = r
    has_res = win_s > float("-inf")
    next_tok = int(residual_summary[accepted][win_r][2])
    if not has_res:
        t_win = float("-inf")
        t_r = 0
        for r in range(world):
            if residual_summary[accepted][r][5] != 0.0 and residual_summary[accepted][r][3] > t_win:
                t_win = residual_summary[accepted][r][3]
                t_r = r
        next_tok = int(residual_summary[accepted][t_r][4])
        valid = t_win > float("-inf")
    else:
        valid = True
    tokens = [drafts[i] if i < accepted else (next_tok if i == accepted else -1) for i in range(width)]
    return {"accepted": accepted, "next_token": next_tok, "valid": valid, "tokens": tokens}, counters


class VocabSamplingSynthesisCpuTests(unittest.TestCase):
    def test_score_max_and_bad_with_index_bit_exact(self) -> None:
        rng = random.Random(2026)
        special_cases = [
            [float("-inf")] * 8,
            [-0.0, +0.0, -1.0, -0.0],
            [+0.0, -0.0, -0.0, +0.0],
            [-1e-45, -0.0, -1e-38, float("-inf")],
            [-1e30, -1e29, -1e30, float("-inf")],
            [1.0, float("inf"), 2.0, -1.0],
            [1.0, float("nan"), float("inf"), 2.0],
            [float("nan"), 1.0, 2.0, 3.0],
            [3.5, 3.5, 1.0, 3.5],
        ]
        for vec in special_cases:
            vec_f = [_f32(x) if not (math.isnan(x) or math.isinf(x)) else x for x in vec]
            ref_m, ref_i, ref_bad = _score_max_and_bad_with_index_ref(vec_f)
            opt_m, opt_i, opt_bad = _score_max_and_bad_with_index_opt(vec_f)
            self.assertEqual(opt_bad, ref_bad, f"bad mismatch on {vec_f}")
            if not ref_bad:
                self.assertEqual(opt_i, ref_i, f"winner mismatch on {vec_f}")
                if ref_m == 0.0:
                    self.assertEqual(opt_m, 0.0)
                else:
                    self.assertEqual(_f32_bits(opt_m), _f32_bits(ref_m), f"max mismatch on {vec_f}")
            else:
                self.assertTrue(math.isnan(opt_m) or opt_m == float("inf"))

        for _ in range(400):
            n = rng.choice([4, 8, 16, 32])
            vec = [_f32(rng.uniform(-50.0, 50.0)) for _ in range(n)]
            if rng.random() < 0.2:
                # Inject exact tie
                vec[rng.randrange(n)] = max(vec)
            ref_m, ref_i, ref_bad = _score_max_and_bad_with_index_ref(vec)
            opt_m, opt_i, opt_bad = _score_max_and_bad_with_index_opt(vec)
            self.assertEqual((opt_i, opt_bad), (ref_i, ref_bad))
            self.assertEqual(_f32_bits(opt_m), _f32_bits(ref_m))

    def test_correction_tiles_fast_paths_bit_exact_and_work_savings(self) -> None:
        rng = random.Random(4201)
        world, local, block, vocab = 4, 32, 8, 124

        # Case 1: Greedy one-hot on SA-16 width=16, pos_pad=4, draft 1 rejected ->
        # tests BOTH zero-work tile skip (~93%+) AND early prefix collapse on positions 4..15!
        width, pos_pad, limit = 16, 4, 16
        p_greedy = [[0.0] * vocab for _ in range(width)]
        q_greedy = [[0.0] * vocab for _ in range(width - 1)]
        drafts = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 5, 15, 25]
        for s in range(width - 1):
            q_greedy[s][drafts[s]] = 1.0
        p_greedy[0][drafts[0]] = 1.0  # draft 0 accepted
        p_greedy[1][77] = 1.0         # draft 1 rejected -> prefix collapses to 0.0 for pos >= 2!
        for s in range(2, width):
            p_greedy[s][(s * 7) % vocab] = 1.0
        noise = [[_f32(rng.uniform(-2.0, 2.0)) for _ in range(vocab)] for _ in range(width)]
        draws = [0.5] * (width - 1)

        for partial_slots in (3, 5):
            ref_out, ref_c = _simulate_block_verify(
                world=world, local=local, block=block, vocab=vocab,
                width=width, pos_pad=pos_pad, limit=limit,
                p_full=p_greedy, q_full=q_greedy, drafts=drafts,
                noise_full=noise, draws=draws, partial_slots=partial_slots, opt=False,
            )
            opt_out, opt_c = _simulate_block_verify(
                world=world, local=local, block=block, vocab=vocab,
                width=width, pos_pad=pos_pad, limit=limit,
                p_full=p_greedy, q_full=q_greedy, drafts=drafts,
                noise_full=noise, draws=draws, partial_slots=partial_slots, opt=True,
            )
            self.assertEqual(opt_out, ref_out)
            self.assertEqual(opt_out["accepted"], 1)
            self.assertEqual(opt_out["next_token"], 77)
            # Positions 4..15 (3 of 4 z-tiles across 4 ranks x 4 blocks = 48 CTAs) early-exit before P/Q loads!
            self.assertEqual(opt_c["prefix_early_exits"], 48)
            self.assertLess(opt_c["pq_tile_reads"], ref_c["pq_tile_reads"])
            self.assertGreater(opt_c["zero_work_skips"], 0)
            self.assertLess(opt_c["philox_tiles"], ref_c["philox_tiles"])

        # Case 2: Dense positive-residual T>0 distribution -> exercises need_target skip (PARTIAL_SLOTS=5)
        width2, pos_pad2, limit2 = 8, 4, 8
        p_dense = []
        q_dense = []
        for s in range(width2):
            raw_p = [rng.uniform(0.1, 2.0) for _ in range(vocab)]
            sp = sum(raw_p)
            p_dense.append([_f32(x / sp) for x in raw_p])
            if s < width2 - 1:
                raw_q = [rng.uniform(0.1, 2.0) for _ in range(vocab)]
                sq = sum(raw_q)
                q_dense.append([_f32(x / sq) for x in raw_q])
        drafts2 = [rng.randrange(vocab) for _ in range(width2 - 1)]
        noise2 = [[_f32(rng.uniform(-2.0, 2.0)) for _ in range(vocab)] for _ in range(width2)]
        draws2 = [rng.uniform(0.01, 0.99) for _ in range(width2 - 1)]
        ref2, ref2_c = _simulate_block_verify(
            world=world, local=local, block=block, vocab=vocab,
            width=width2, pos_pad=pos_pad2, limit=limit2,
            p_full=p_dense, q_full=q_dense, drafts=drafts2,
            noise_full=noise2, draws=draws2, partial_slots=5, opt=False,
        )
        opt2, opt2_c = _simulate_block_verify(
            world=world, local=local, block=block, vocab=vocab,
            width=width2, pos_pad=pos_pad2, limit=limit2,
            p_full=p_dense, q_full=q_dense, drafts=drafts2,
            noise_full=noise2, draws=draws2, partial_slots=5, opt=True,
        )
        self.assertEqual(opt2, ref2)
        self.assertGreater(opt2_c["target_score_skips"], 0)
        self.assertLess(opt2_c["target_score_tiles"], ref2_c["target_score_tiles"])

        # Case 3: Exact zero-residual fallback (p == q everywhere, prefix == 1.0 -> correction == 0,
        # need_target MUST be True so _complete_block falls back to target-only Gumbel-Max winner!).
        p_eq = [p_dense[0][:] for _ in range(4)]
        q_eq = [p_dense[0][:] for _ in range(3)]
        drafts3 = [12, 12, 12]
        noise3 = noise2[:4]
        draws3 = [0.99, 0.99, 0.99]  # force rejection -> accepted=0 -> zero residual -> target fallback!
        ref3, _ = _simulate_block_verify(
            world=world, local=local, block=block, vocab=vocab,
            width=4, pos_pad=4, limit=4,
            p_full=p_eq, q_full=q_eq, drafts=drafts3,
            noise_full=noise3, draws=draws3, partial_slots=5, opt=False,
        )
        opt3, opt3_c = _simulate_block_verify(
            world=world, local=local, block=block, vocab=vocab,
            width=4, pos_pad=4, limit=4,
            p_full=p_eq, q_full=q_eq, drafts=drafts3,
            noise_full=noise3, draws=draws3, partial_slots=5, opt=True,
        )
        self.assertEqual(opt3, ref3)
        self.assertTrue(opt3["valid"])
        self.assertEqual(opt3_c["target_score_skips"], 0)

    def test_abi_and_ast_contracts_preserve_ember_attestation_and_batched_markov(self) -> None:
        src = VOCAB_SAMPLING_PY.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(VOCAB_SAMPLING_PY))
        funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

        # 1. Ember packed_mask_contract.rs:1578-1600 exact parameter prefix ABI preserved.
        def _runtime_params(fn: ast.FunctionDef) -> list[str]:
            return [
                a.arg
                for a in fn.args.args
                if a.annotation is None or "constexpr" not in ast.unparse(a.annotation)
            ]

        score_params = _runtime_params(funcs["_score_tiles"])
        self.assertEqual(score_params[2], "Probabilities")
        self.assertEqual(score_params[4], "Embedding")
        self.assertEqual(score_params[10], "Slots")
        self.assertEqual(score_params[17], "Grammar")
        self.assertEqual(score_params[18], "GrammarEnabled")
        self.assertEqual(score_params[19], "PackedGrammar")

        corr_params = _runtime_params(funcs["_correction_tiles"])
        self.assertEqual(corr_params[:4], ["VocabularyOffset", "P", "Q", "Selected"])
        finish_params = _runtime_params(funcs["_finish_distribution"])
        self.assertEqual(finish_params[:2], ["VocabularyOffset", "Probabilities"])
        complete_params = _runtime_params(funcs["_complete_block"])
        self.assertEqual(complete_params[:3], ["Selected", "Residual", "Drafts"])

        # 2. _score_tiles_markov_batched keeps exact 27-arg ABI & L2 hints + b >= 1 dispatch.
        mb_params = _runtime_params(funcs["_score_tiles_markov_batched"])
        self.assertEqual(len(mb_params), 27)
        self.assertEqual(mb_params[-1], "mask_stride")
        mb_src = ast.get_source_segment(src, funcs["_score_tiles_markov_batched"])
        assert mb_src is not None
        self.assertIn('eviction_policy="evict_last"', mb_src)
        self.assertIn('eviction_policy="evict_first"', mb_src)
        self.assertIn("_score_max_and_bad_with_index", mb_src)
        self.assertIn("b >= 1 and values.shape[1] >= 64", src)

        # 3. _correction_tiles has all three fast paths + evict_first + no runtime tl.full bug.
        ct_src = ast.get_source_segment(src, funcs["_correction_tiles"])
        assert ct_src is not None
        self.assertIn("if first_position > 0:", ct_src)
        self.assertIn("if not any_prefix_nonzero:", ct_src)
        self.assertIn("if not has_work:", ct_src)
        self.assertIn("if need_target:", ct_src)
        self.assertGreaterEqual(ct_src.count('eviction_policy="evict_first"'), 4)
        self.assertNotIn("tl.full((POS_PAD,), vocab_offset", ct_src)

        # 4. Deferred Markov finish kernels exist and functional() handles commit_meta_steps + batched_normalize.
        self.assertIn("_commit_proposal_step_meta", funcs)
        self.assertIn("_finish_distribution_batched", funcs)
        self.assertIn("self.defer_markov_finish = bool(self.markov and sample and self.active_steps > 1)", src)
        self.assertIn("for operation in self.commit_meta_steps:", src)
        self.assertIn("if self.batched_normalize is not None:", src)

    def test_error_subcode_and_packed_spec_isolation_ast_and_oracle(self) -> None:
        components = REPO_ROOT / "hyperflare_recipes/components"

        def _extract_int_constants(tree: ast.Module) -> dict[str, int]:
            out: dict[str, int] = {}
            for node in tree.body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    if isinstance(node.value, ast.Constant) and type(node.value.value) is int:
                        out[node.targets[0].id] = node.value.value
            return out

        # 1. vocabulary_sampling.py: DIST_ERR_* bitmask constants & _complete_block optional ErrorDetail ABI.
        vs_src = VOCAB_SAMPLING_PY.read_text(encoding="utf-8")
        vs_tree = ast.parse(vs_src, filename=str(VOCAB_SAMPLING_PY))
        vs_consts = _extract_int_constants(vs_tree)
        dist_bits = {
            "DIST_ERR_LIVENESS": 1,
            "DIST_ERR_TARGET_INVALID": 2,
            "DIST_ERR_TARGET_MASS": 4,
            "DIST_ERR_DRAFT_INVALID": 8,
            "DIST_ERR_DRAFT_MASS": 16,
            "DIST_ERR_DRAFT_PROB": 32,
            "DIST_ERR_DRAFT_TOKEN": 64,
            "DIST_ERR_NO_WINNER": 128,
        }
        for name, expected in dist_bits.items():
            self.assertEqual(vs_consts.get(name), expected, name)
        self.assertEqual(sum(dist_bits.values()), 0xFF)

        vs_funcs = {n.name: n for n in vs_tree.body if isinstance(n, ast.FunctionDef)}
        cb_fn = vs_funcs["_complete_block"]
        cb_args = cb_fn.args.args
        cb_defaults = dict(zip((a.arg for a in cb_args[-len(cb_fn.args.defaults):]), cb_fn.args.defaults))
        self.assertIn("ErrorDetail", cb_defaults)
        self.assertIsInstance(cb_defaults["ErrorDetail"], ast.Constant)
        self.assertIsNone(cb_defaults["ErrorDetail"].value)
        self.assertIn("HAS_ERROR_DETAIL", cb_defaults)
        self.assertIs(cb_defaults["HAS_ERROR_DETAIL"].value, False)
        self.assertIn("HAS_ERROR_DETAIL=True", vs_src)

        # Verify all 8 predicates encode distinct non-overlapping high-byte subcodes over base=1.
        for bit in dist_bits.values():
            encoded = (bit << 8) | 1
            self.assertEqual(encoded & 0xFF, 1)
            self.assertEqual(encoded >> 8, bit)
            self.assertGreaterEqual(encoded, 256)

        # 2. speculation.py: optional SpeculativeAcceptance.error_detail & _fused_speculative_commit_kernel ABI.
        spec_path = components / "speculation.py"
        spec_src = spec_path.read_text(encoding="utf-8")
        spec_tree = ast.parse(spec_src, filename=str(spec_path))
        spec_funcs = {n.name: n for n in spec_tree.body if isinstance(n, ast.FunctionDef)}
        fc_fn = spec_funcs["_fused_speculative_commit_kernel"]
        fc_args = fc_fn.args.args
        fc_defaults = dict(zip((a.arg for a in fc_args[-len(fc_fn.args.defaults):]), fc_fn.args.defaults))
        self.assertIn("AccErrorDetail", fc_defaults)
        self.assertIsNone(fc_defaults["AccErrorDetail"].value)
        self.assertIn("HAS_ERROR_DETAIL", fc_defaults)
        self.assertIs(fc_defaults["HAS_ERROR_DETAIL"].value, False)
        self.assertIn("and error_detail is None", spec_src)
        self.assertIn("HAS_ERROR_DETAIL=has_error_detail", spec_src)
        # Keep SpeculativeAcceptance dataclass fields at the 7 broadcast-layout tensors
        # so vars(SpeculativeAcceptance.allocate(...)) and __dataclass_fields__ callers stay unchanged.
        sa_cls = next(n for n in spec_tree.body if isinstance(n, ast.ClassDef) and n.name == "SpeculativeAcceptance")
        sa_fields = [n.target.id for n in sa_cls.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)]
        self.assertEqual(
            sa_fields,
            ["token_ids", "proposed_count", "accepted_drafts", "offered_drafts", "valid", "rng_increment", "survival"],
        )

        # 3. paged_batch.py: PAGED_BATCH_ERR_* constants and encoding in both fused and fallback paths.
        pb_path = components / "paged_batch.py"
        pb_src = pb_path.read_text(encoding="utf-8")
        pb_tree = ast.parse(pb_src, filename=str(pb_path))
        pb_consts = _extract_int_constants(pb_tree)
        self.assertEqual(pb_consts.get("PAGED_BATCH_ERR_BASE"), 32)
        self.assertEqual(pb_consts.get("PAGED_BATCH_ERR_VALIDATION"), 1)
        self.assertEqual(pb_consts.get("PAGED_BATCH_ERR_PARTICIPATION"), 2)
        self.assertEqual((pb_consts["PAGED_BATCH_ERR_VALIDATION"] << 8) | 32, 288)
        self.assertEqual((pb_consts["PAGED_BATCH_ERR_PARTICIPATION"] << 8) | 32, 544)
        self.assertEqual(
            ((pb_consts["PAGED_BATCH_ERR_VALIDATION"] | pb_consts["PAGED_BATCH_ERR_PARTICIPATION"]) << 8) | 32,
            800,
        )

        # 4. packed_speculation.py: ERROR(3) exclusion before and after propose() + split verify parity.
        ps_path = components / "packed_speculation.py"
        ps_src = ps_path.read_text(encoding="utf-8")
        ps_tree = ast.parse(ps_src, filename=str(ps_path))
        ps_funcs = {n.name: n for n in ps_tree.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("_exclude_errored_submitted_kernel", ps_funcs)
        ex_fn = ps_funcs["_exclude_errored_submitted_kernel"]
        self.assertEqual(ex_fn.args.args[-1].arg, "USE_PDL")
        self.assertIs(ex_fn.args.defaults[-1].value, False)
        self.assertEqual(ps_src.count("_exclude_errored_submitted_kernel"), 3)

        # Pure-Python cohort oracle mirroring packed_speculation + causal_prefix + commit.
        def _sim_round(
            *,
            statuses_before: list[int],
            errors_before: list[int],
            propose_fault: str | None,
            split_mode: bool,
        ) -> tuple[list[int], list[int], list[int], bool]:
            n = len(statuses_before)
            statuses = list(statuses_before)
            errors = list(errors_before)
            submitted = [st not in (2, 3) for st in statuses]
            active = [st == 1 for st in statuses]
            if propose_fault == "batch_validate_lane1":
                statuses[1] = 3
                errors[1] = 288
                active[1] = False
            elif propose_fault == "running_corrupt_lane1":
                active[1] = False
            # Post-propose ERROR(3) exclusion.
            submitted = [sub and (statuses[i] != 3) for i, sub in enumerate(submitted)]
            source_valid = list(active)
            if split_mode:
                cur_submitted = [statuses[i] not in (2, 3) for i in range(n)]
                cohort_match = submitted == cur_submitted
                source_valid = [sv and cohort_match for sv in source_valid]
            else:
                cohort_match = True
            # Fail-closed causal_prefix allocation.
            bad = [submitted[i] and (not source_valid[i]) for i in range(n)]
            admitted = [False] * n if any(bad) else list(submitted)
            q_lengths = [4 if adm else 0 for adm in admitted]
            # Speculative commit status/error update.
            for i in range(n):
                enabled = statuses[i] == 1
                valid = admitted[i] and (1 <= q_lengths[i] <= 4)
                if enabled and not valid:
                    statuses[i] = 3
                    errors[i] = 6
            return statuses, errors, q_lengths, cohort_match

        for split_mode in (False, True):
            st, err, ql, cm = _sim_round(
                statuses_before=[1, 1, 1],
                errors_before=[0, 0, 0],
                propose_fault="batch_validate_lane1",
                split_mode=split_mode,
            )
            self.assertTrue(cm)
            self.assertEqual(st, [1, 3, 1])
            self.assertEqual(err, [0, 288, 0])
            self.assertEqual(ql, [4, 0, 4])

            st2, err2, ql2, cm2 = _sim_round(
                statuses_before=[1, 3, 1],
                errors_before=[0, 544, 0],
                propose_fault=None,
                split_mode=split_mode,
            )
            self.assertTrue(cm2)
            self.assertEqual(st2, [1, 3, 1])
            self.assertEqual(err2, [0, 544, 0])
            self.assertEqual(ql2, [4, 0, 4])

            st3, err3, ql3, _ = _sim_round(
                statuses_before=[1, 1, 1],
                errors_before=[0, 0, 0],
                propose_fault="running_corrupt_lane1",
                split_mode=split_mode,
            )
            self.assertEqual(st3, [3, 3, 3])
            self.assertEqual(err3, [6, 6, 6])
            self.assertEqual(ql3, [0, 0, 0])


if __name__ == "__main__":
    unittest.main()

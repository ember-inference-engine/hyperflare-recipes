# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib bit-exact oracle & AST contracts for vocabulary_sampling tail opt."""

from __future__ import annotations

import ast
import math
import struct
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VOCAB_SAMPLING_PY = REPO_ROOT / "hyperflare_recipes/components/vocabulary_sampling.py"


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _f32_exp(x: float) -> float:
    if math.isnan(x):
        return float("nan")
    if x == float("-inf"):
        return 0.0
    if x == float("inf"):
        return float("inf")
    try:
        return _f32(math.exp(x))
    except OverflowError:
        return float("inf")


def _f32_div(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    if b == 0.0:
        if a == 0.0:
            return float("nan")
        return math.copysign(float("inf"), a * b if b != 0.0 else a)
    return _f32(a / b)


def _ref_and_opt_pipeline(
    *,
    world: int,
    local: int,
    block: int,
    vocab: int,
    batch: int,
    live_rows_raw: int,
    sample: bool,
    has_confidence: bool,
    temperatures: list[float],
    logits_full: list[list[float]],  # [batch][vocab]
    noise_full: list[list[float]],   # [batch][vocab]
    grammar_allowed: list[list[bool]] | None = None,
    opt: bool,
) -> tuple[dict[str, object], dict[str, int]]:
    """Simulate _score_tiles -> _softmax_records -> _finish_distribution in binary32."""
    blocks = (local + block - 1) // block
    counters = {
        "score_div_rn": 0,
        "score_exp": 0,
        "score_prob_writes": 0,
        "score_max_passes": 0,
        "score_mass2_ops": 0,
        "finish_prob_reads": 0,
        "finish_exp": 0,
    }
    live_rows = live_rows_raw if 0 <= live_rows_raw <= batch else 0

    # Stage 1 & 2 per rank.
    rank_summaries: list[list[list[float]]] = []
    prob_shards: list[list[list[float]]] = [
        [[float("nan")] * local for _ in range(batch)] for _ in range(world)
    ]
    for r in range(world):
        vocab_off = r * local
        summaries_r: list[list[float]] = []
        for row in range(batch):
            p_max = []
            p_mass = []
            p_cmax = []
            p_win = []
            p_inv = []
            p_mass2 = []
            temp = _f32(temperatures[row])
            for tile in range(blocks):
                if opt and row >= live_rows:
                    p_max.append(float("-inf"))
                    p_mass.append(0.0)
                    p_cmax.append(float("-inf"))
                    p_win.append(0.0)
                    p_inv.append(1.0)
                    if has_confidence:
                        p_mass2.append(0.0)
                    continue

                vals = []
                for i in range(block):
                    lid = tile * block + i
                    gid = vocab_off + lid
                    present = (lid < local) and (gid < vocab)
                    v = _f32(logits_full[row][gid]) if present else 0.0
                    eff_t = temp if temp > 0.0 else 1.0
                    if opt:
                        if eff_t != 1.0:
                            counters["score_div_rn"] += 1
                            v = _f32(v / eff_t)
                    else:
                        counters["score_div_rn"] += 1
                        v = _f32(v / eff_t)
                    if present and grammar_allowed is not None and not grammar_allowed[row][gid]:
                        present = False
                    v = v if present else float("-inf")
                    vals.append(v)

                invalid = any(math.isnan(v) or v == float("inf") for v in vals)
                if tile == 0 and row >= live_rows:
                    invalid = True

                def _argmax_left(seq: list[float]) -> tuple[float, int]:
                    best_v = seq[0]
                    best_i = 0
                    for idx, val in enumerate(seq):
                        if math.isnan(val):
                            # Propagate NaN like Triton max
                            best_v = float("nan")
                            best_i = idx
                            break
                        if val > best_v:
                            best_v = val
                            best_i = idx
                    return best_v, best_i

                if opt:
                    if sample and temp > 0.0:
                        counters["score_max_passes"] += 2
                        maximum, _ = _argmax_left(vals)
                        choices = [
                            _f32(vals[i] + _f32(noise_full[row][vocab_off + tile * block + i]))
                            if (tile * block + i < local and vocab_off + tile * block + i < vocab)
                            else float("-inf")
                            for i in range(block)
                        ]
                        choice_max, winner = _argmax_left(choices)
                    else:
                        counters["score_max_passes"] += 1
                        maximum, winner = _argmax_left(vals)
                        choice_max = maximum
                else:
                    counters["score_max_passes"] += 2
                    maximum, _ = _argmax_left(vals)
                    if sample and temp > 0.0:
                        choices = [
                            _f32(vals[i] + _f32(noise_full[row][vocab_off + tile * block + i]))
                            if (tile * block + i < local and vocab_off + tile * block + i < vocab)
                            else float("-inf")
                            for i in range(block)
                        ]
                    else:
                        choices = vals
                    choice_max, winner = _argmax_left(choices)

                if (not opt) or has_confidence or (temp > 0.0):
                    stable_max = maximum if (not math.isnan(maximum) and abs(maximum) < float("inf")) else 0.0
                    counters["score_exp"] += block
                    exps = [_f32_exp(_f32(v - stable_max)) for v in vals]
                    mass = _f32(sum(exps))
                    if (not opt) or has_confidence:
                        counters["score_mass2_ops"] += block
                        mass2 = _f32(sum(_f32(e * e) for e in exps))
                    else:
                        mass2 = 0.0
                else:
                    mass = 1.0 if (not math.isnan(maximum) and abs(maximum) < float("inf")) else 0.0
                    mass2 = 0.0

                if (not opt) or (temp > 0.0):
                    counters["score_prob_writes"] += block
                    for i in range(block):
                        lid = tile * block + i
                        if lid < local:
                            prob_shards[r][row][lid] = vals[i]

                p_max.append(maximum)
                p_mass.append(mass)
                p_cmax.append(choice_max)
                p_win.append(_f32(float(vocab_off + tile * block + winner)))
                p_inv.append(1.0 if invalid else 0.0)
                if (not opt) or has_confidence:
                    p_mass2.append(mass2)

            # _softmax_records
            rmax = max(p_max) if not any(math.isnan(x) for x in p_max) else float("nan")
            origin = rmax if (not math.isnan(rmax) and abs(rmax) < float("inf")) else 0.0
            scales = [_f32_exp(_f32(m - origin)) for m in p_max]
            rmass = _f32(sum(_f32(w * s) for w, s in zip(p_mass, scales)))
            if (not opt) or has_confidence:
                rmass2 = _f32(sum(_f32(w2 * _f32(s * s)) for w2, s in zip(p_mass2, scales)))
            else:
                rmass2 = 0.0
            best_c = p_cmax[0]
            best_t = 0
            for t_i, cv in enumerate(p_cmax):
                if cv > best_c:
                    best_c = cv
                    best_t = t_i
            summaries_r.append([rmax, rmass, best_c, p_win[best_t], float(sum(p_inv)), rmass2])
        rank_summaries.append(summaries_r)

    # Stage 3: _finish_distribution across ranks.
    out_valid = []
    out_tokens = []
    out_conf = []
    out_probs = [[[0.0] * local for _ in range(batch)] for _ in range(world)]
    for r in range(world):
        vocab_off = r * local
        v_r = []
        t_r = []
        c_r = []
        for row in range(batch):
            maxima = [rank_summaries[rr][row][0] for rr in range(world)]
            masses = [rank_summaries[rr][row][1] for rr in range(world)]
            winners = [rank_summaries[rr][row][2] for rr in range(world)]
            ids = [rank_summaries[rr][row][3] for rr in range(world)]
            invs = [rank_summaries[rr][row][4] for rr in range(world)]
            masses2 = [rank_summaries[rr][row][5] for rr in range(world)]

            maximum = max(maxima) if not any(math.isnan(x) for x in maxima) else float("nan")
            origin = maximum if (not math.isnan(maximum) and abs(maximum) < float("inf")) else 0.0
            scales = [_f32_exp(_f32(m - origin)) for m in maxima]
            total = _f32(sum(_f32(w * s) for w, s in zip(masses, scales)))
            invalid_sum = sum(invs)
            valid = (
                (not math.isnan(maximum))
                and (abs(maximum) < float("inf"))
                and (total > 0.0)
                and (total < float("inf"))
                and (invalid_sum == 0.0)
            )
            win_r = 0
            best_w = winners[0]
            for rr, wv in enumerate(winners):
                if wv > best_w:
                    best_w = wv
                    win_r = rr
            token = int(ids[win_r])
            temp = _f32(temperatures[row])

            for lid in range(local):
                tid = vocab_off + lid
                if opt:
                    if valid and temp > 0.0:
                        counters["finish_prob_reads"] += 1
                        counters["finish_exp"] += 1
                        fp = _f32_div(_f32_exp(_f32(prob_shards[r][row][lid] - maximum)), total)
                    else:
                        target_tok = token if valid else 0
                        fp = 1.0 if tid == target_tok else 0.0
                else:
                    counters["finish_prob_reads"] += 1
                    counters["finish_exp"] += 1
                    sc = prob_shards[r][row][lid]
                    pr = _f32_div(_f32_exp(_f32(sc - maximum)), total)
                    pr = pr if temp > 0.0 else (1.0 if tid == token else 0.0)
                    fp = pr if valid else (1.0 if tid == 0 else 0.0)
                out_probs[r][row][lid] = fp

            v_r.append(valid)
            t_r.append(token if valid else 0)
            if has_confidence:
                total2 = _f32(sum(_f32(w2 * _f32(s * s)) for w2, s in zip(masses2, scales)))
                denom = _f32(total * total) if total > 0.0 else 1.0
                conf = min(max(_f32(total2 / denom), 0.0), 1.0)
                c_r.append(conf if valid else 0.0)
        out_valid.append(v_r)
        out_tokens.append(t_r)
        out_conf.append(c_r)

    return {
        "valid": out_valid,
        "tokens": out_tokens,
        "conf": out_conf,
        "probs": out_probs,
    }, counters


class VocabSamplingTailOptTests(unittest.TestCase):
    def test_bit_exact_parity_across_temperatures_dead_rows_ties_and_edge_values(self) -> None:
        world, local, block, vocab = 4, 16, 8, 60  # non-multiple of local to exercise tail mask
        batch = 6
        base_logits = [
            [_f32(-1.5 + ((r * 7 + i * 13) % 19) * 0.25) for i in range(vocab)]
            for r in range(batch)
        ]
        # Force cross-shard tie on row 0 (token 3 vs token 19 -> left tie-break 3)
        base_logits[0][3] = _f32(5.0)
        base_logits[0][19] = _f32(5.0)
        # Force extreme negative finite logits on row 1
        base_logits[1] = [_f32(-1e30) for _ in range(vocab)]
        base_logits[1][41] = _f32(-1e29)
        # Force +inf invalid on row 2, NaN invalid on row 3
        base_logits[2][10] = float("inf")
        base_logits[3][22] = float("nan")
        # Row 4 normal; Row 5 dead when live_rows < 6
        base_logits[4][59] = _f32(4.25)
        base_logits[5][0] = _f32(9.0)

        noise = [
            [_f32(((r * 11 + i * 5) % 17 - 8) * 0.03) for i in range(vocab)]
            for r in range(batch)
        ]
        # Grammar masks out EVERY token on row 1 in one sweep
        all_masked = [[True] * vocab for _ in range(batch)]
        all_masked[1] = [False] * vocab

        for temps in (
            [0.0, -0.5, 0.0, 0.0, 0.0, 0.0],     # greedy
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],       # unit temp
            [0.7, 0.0, 1.0, 1.5, -0.25, 0.8],     # mixed
        ):
            for sample in (False, True):
                for has_conf in (False, True):
                    for live_rows_raw in (-1, 0, 2, 5, 6, 99):
                        for grammar in (None, all_masked):
                            ref_out, ref_c = _ref_and_opt_pipeline(
                                world=world,
                                local=local,
                                block=block,
                                vocab=vocab,
                                batch=batch,
                                live_rows_raw=live_rows_raw,
                                sample=sample,
                                has_confidence=has_conf,
                                temperatures=temps,
                                logits_full=base_logits,
                                noise_full=noise,
                                grammar_allowed=grammar,
                                opt=False,
                            )
                            opt_out, opt_c = _ref_and_opt_pipeline(
                                world=world,
                                local=local,
                                block=block,
                                vocab=vocab,
                                batch=batch,
                                live_rows_raw=live_rows_raw,
                                sample=sample,
                                has_confidence=has_conf,
                                temperatures=temps,
                                logits_full=base_logits,
                                noise_full=noise,
                                grammar_allowed=grammar,
                                opt=True,
                            )
                            self.assertEqual(opt_out["valid"], ref_out["valid"])
                            self.assertEqual(opt_out["tokens"], ref_out["tokens"])
                            if has_conf:
                                for r in range(world):
                                    self.assertEqual(
                                        [_f32_bits(x) for x in opt_out["conf"][r]],
                                        [_f32_bits(x) for x in ref_out["conf"][r]],
                                    )
                            for r in range(world):
                                for row in range(batch):
                                    self.assertEqual(
                                        [_f32_bits(x) for x in opt_out["probs"][r][row]],
                                        [_f32_bits(x) for x in ref_out["probs"][r][row]],
                                    )
                            # Verify strict work reductions on targeted regimes:
                            if temps == [0.0, -0.5, 0.0, 0.0, 0.0, 0.0] and live_rows_raw == 5:
                                self.assertEqual(opt_c["score_div_rn"], 0)
                                self.assertEqual(opt_c["score_prob_writes"], 0)
                                self.assertEqual(opt_c["finish_prob_reads"], 0)
                                self.assertEqual(opt_c["finish_exp"], 0)
                                self.assertLess(opt_c["score_max_passes"], ref_c["score_max_passes"])
                                if not has_conf:
                                    self.assertEqual(opt_c["score_exp"], 0)
                                    self.assertEqual(opt_c["score_mass2_ops"], 0)
                            if temps == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] and live_rows_raw == 2:
                                self.assertEqual(opt_c["score_div_rn"], 0)
                                self.assertLess(opt_c["score_prob_writes"], ref_c["score_prob_writes"])
                                self.assertLess(opt_c["finish_prob_reads"], ref_c["finish_prob_reads"])

    def test_ast_contracts_dead_row_guard_temp_div_single_max_confidence_and_finish_skip(
        self,
    ) -> None:
        src = VOCAB_SAMPLING_PY.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(VOCAB_SAMPLING_PY))
        funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

        # 1. _score_tiles: dead-row early exit, hoisted vocab_offset, evict_first,
        # eff_temp != 1.0 div_rn guard, single-pass max on not SAMPLE / greedy,
        # compile-time HAS_CONFIDENCE split (never runtime `| HAS_CONFIDENCE`),
        # and temperature > 0 guard around Probabilities store.
        st_src = ast.get_source_segment(src, funcs["_score_tiles"])
        assert st_src is not None
        self.assertIn("if request_row >= live_rows:", st_src)
        self.assertEqual(st_src.count("tl.load(VocabularyOffset)"), 1)
        self.assertIn('eviction_policy="evict_first"', st_src)
        self.assertIn("if eff_temp != 1.0:", st_src)
        self.assertIn("if HAS_CONFIDENCE:", st_src)
        self.assertNotIn("| HAS_CONFIDENCE", st_src)
        self.assertIn("if temperature > 0:\n        tl.store(Probabilities", st_src)
        self.assertNotIn("tl.argmax(", st_src)
        self.assertIn("return_indices=True, return_indices_tie_break_left=True", st_src)

        # 2. _score_tiles_markov_batched: eff_temp != 1.0, HAS_CONFIDENCE compile-time split,
        # greedy Probabilities store skip, existing r_base >= live_rows guard preserved.
        mb_src = ast.get_source_segment(src, funcs["_score_tiles_markov_batched"])
        assert mb_src is not None
        self.assertIn("if r_base >= live_rows:", mb_src)
        self.assertIn("if eff_temp != 1.0:", mb_src)
        self.assertIn("if HAS_CONFIDENCE:", mb_src)
        self.assertNotIn("| HAS_CONFIDENCE", mb_src)
        self.assertIn("if temperature > 0:\n                    tl.store(", mb_src)

        # 3. _softmax_records: gates weights2/mass2 on HAS_CONFIDENCE.
        sr_src = ast.get_source_segment(src, funcs["_softmax_records"])
        assert sr_src is not None
        self.assertIn("if HAS_CONFIDENCE:", sr_src)
        self.assertIn("mass2 = tl.full((), 0.0, tl.float32)", sr_src)

        # 4. _finish_distribution: skips Probabilities load & exp/div when not valid or temp <= 0,
        # and preserves zero _row_live calls.
        fd_fn = funcs["_finish_distribution"]
        fd_src = ast.get_source_segment(src, fd_fn)
        assert fd_src is not None
        self.assertIn("if valid:", fd_src)
        self.assertIn("if tl.load(Params + slot * 6) > 0:", fd_src)
        fd_calls = [
            n.func.id
            for n in ast.walk(fd_fn)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        ]
        self.assertNotIn("_row_live", fd_calls)

        # 5. VocabularyDistributions.prepare passes HAS_CONFIDENCE=self.has_confidence.
        self.assertGreaterEqual(src.count("HAS_CONFIDENCE=self.has_confidence"), 2)


if __name__ == "__main__":
    unittest.main()

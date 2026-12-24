# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU TRITON_INTERPRET tests for greedy (temperature <= 0) vocabulary-parallel draft sampling."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest


_INTERPRET_SCRIPT = r"""
import numpy as np
import torch
import triton
import triton.language as tl
from triton.runtime.interpreter import TensorHandle
from triton.language.extra.cuda import libdevice
import hyperflare_recipes.components.markov_sampling as _ms

# Triton's CPU interpreter lacks CUDA libdevice.log1p; provide an exact FP32 shim for testing.
def _interp_log1p(x, _semantic=None):
    return tl.tensor(TensorHandle(np.log1p(x.handle.data.astype(np.float32)), tl.float32), tl.float32)

libdevice.log1p = _interp_log1p
_ms.libdevice.log1p = _interp_log1p

from hyperflare_recipes.components.vocabulary_sampling import (
    _WORDS,
    _complete_block,
    _correction_records,
    _correction_tiles,
    _finish_distribution,
    _score_tiles,
    _score_tiles_markov_batched,
    _selected_records,
    _softmax_records,
)

RUNNING = 1
VOCAB = 128
WORLD = 2
LOCAL = VOCAB // WORLD
BLOCK = 64
BLOCKS = LOCAL // BLOCK
BATCH = 4
WIDTH = 3
DRAFTS = WIDTH - 1
CAPACITY = BATCH
RANK = 64


def run_sharded_distribution(
    logits_full,
    params,
    *,
    sample: bool,
    step: int = 0,
    seeds=None,
    offsets=None,
    markov_batched: bool = False,
    embedding=None,
    head_shards=None,
    pending=None,
    drafts=None,
):
    slots = torch.arange(BATCH, dtype=torch.int32)
    generations = torch.full((BATCH,), 7, dtype=torch.int64)
    live_rows = torch.tensor([BATCH], dtype=torch.int32)
    req_gen = torch.full((CAPACITY,), 7, dtype=torch.int64)
    status = torch.full((CAPACITY,), RUNNING, dtype=torch.int32)
    top_k = torch.zeros((CAPACITY,), dtype=torch.int32)
    histogram = torch.zeros((CAPACITY, VOCAB), dtype=torch.int32)
    grammar = torch.zeros((CAPACITY, (VOCAB + 31) // 32), dtype=torch.int32)
    grammar_en = torch.zeros((CAPACITY,), dtype=torch.int32)
    if seeds is None:
        seeds = torch.tensor([11, 22, 33, 44], dtype=torch.int64)
    if offsets is None:
        offsets = torch.tensor([100, 200, 300, 400], dtype=torch.int64)
    if pending is None:
        pending = torch.zeros((BATCH,), dtype=torch.int64)
    if drafts is None:
        drafts = torch.zeros((BATCH, DRAFTS), dtype=torch.int64)
    dummy = torch.zeros((1,), dtype=torch.int32)

    n_dist = BATCH if sample else BATCH * WIDTH
    probs_shards = []
    summaries = []
    for rank in range(WORLD):
        v_off = torch.tensor([rank * LOCAL], dtype=torch.int32)
        shard_logits = logits_full[..., rank * LOCAL : (rank + 1) * LOCAL].contiguous()
        shard_probs = torch.zeros((BATCH, DRAFTS if sample else WIDTH, LOCAL), dtype=torch.float32)
        partials = torch.zeros((n_dist, 6, BLOCKS), dtype=torch.float32)
        summary = torch.zeros((n_dist, _WORDS), dtype=torch.float32)
        if markov_batched:
            _score_tiles_markov_batched[(BLOCKS, (BATCH + 3) // 4)](
                v_off, shard_logits, shard_probs, partials,
                embedding, head_shards[rank], dummy, pending, drafts,
                histogram, slots, generations, live_rows, req_gen, status,
                params, top_k, grammar, grammar_en, seeds, offsets, dummy, dummy,
                shard_logits.stride(0), shard_logits.stride(1), histogram.stride(0), grammar.stride(0),
                LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=DRAFTS, DRAFTS=DRAFTS, PREFIX=DRAFTS,
                BLOCKS=BLOCKS, CAPACITY=CAPACITY, BATCH=BATCH, RUNNING=RUNNING,
                MARKOV=True, RANK=RANK, FP8=False, SAMPLE=True, STEP=step, BLOCK=BLOCK,
                ROWS_PER_CTA=4, HAS_LIMITS=False, HAS_GATE=False,
            )
        else:
            _score_tiles[(BLOCKS, n_dist)](
                v_off, shard_logits, shard_probs, partials,
                dummy, dummy, dummy, pending, drafts,
                histogram, slots, generations, live_rows, req_gen, status,
                params, top_k, grammar, grammar_en, seeds, offsets,
                dummy, dummy, dummy, dummy, dummy,
                shard_logits.stride(0), shard_logits.stride(1), histogram.stride(0), grammar.stride(0),
                LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=DRAFTS if sample else WIDTH,
                DRAFTS=DRAFTS, PREFIX=DRAFTS, BLOCKS=BLOCKS, CAPACITY=CAPACITY,
                BATCH=BATCH, RUNNING=RUNNING, MARKOV=False, RANK=1, FP8=False,
                SAMPLE=sample, STEP=step, BLOCK=BLOCK,
                HAS_LIMITS=False, HAS_INDICES=False, HAS_GATE=False, GRAMMAR_WIDTH=0,
            )
        _softmax_records[(n_dist,)](partials, summary, dummy, BLOCKS=BLOCKS, PAD=max(1, BLOCKS), HAS_GATE=False)
        probs_shards.append(shard_probs)
        summaries.append(summary)

    gathered = torch.stack(summaries, dim=1).contiguous()  # (n_dist, WORLD, _WORDS)
    valid_shards = []
    tokens_shards = []
    masses_shards = []
    conf_shards = []
    for rank in range(WORLD):
        v_off = torch.tensor([rank * LOCAL], dtype=torch.int32)
        valid = torch.zeros((BATCH, DRAFTS if sample else WIDTH), dtype=torch.bool)
        tokens = torch.zeros((BATCH, DRAFTS if sample else WIDTH), dtype=torch.int64)
        masses = torch.zeros((BATCH, DRAFTS if sample else WIDTH, BLOCKS), dtype=torch.float32)
        conf = torch.zeros((BATCH, DRAFTS if sample else WIDTH), dtype=torch.float32)
        _finish_distribution[(BLOCKS, n_dist)](
            v_off, probs_shards[rank], gathered, valid, tokens, masses, conf,
            dummy, slots, generations, live_rows, req_gen, status, params, dummy, dummy, dummy,
            LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=DRAFTS if sample else WIDTH,
            STEP=step, WORLD=WORLD, CAPACITY=CAPACITY, BATCH=BATCH, RUNNING=RUNNING,
            SAMPLE=sample, BLOCK=BLOCK, BLOCKS=BLOCKS, RANK_PAD=WORLD,
            HAS_MASSES=True, HAS_LIMITS=False, HAS_CONFIDENCE=sample, HAS_INDICES=False, HAS_GATE=False,
        )
        valid_shards.append(valid)
        tokens_shards.append(tokens)
        masses_shards.append(masses)
        conf_shards.append(conf)
    return probs_shards, valid_shards, tokens_shards, masses_shards, conf_shards


# --- Test 1: _score_tiles + _finish_distribution greedy (temp=0.0 and temp=-0.5) ---
# Craft very close top-2 logits (0.05 gap) where Gumbel noise (std ~1.81) would flip argmax ~49% of the time.
gen = torch.Generator().manual_seed(1234)
draft_logits = torch.full((BATCH, DRAFTS, VOCAB), -2.0, dtype=torch.float32)
expected_winners = [
    [5, 73],     # row 0: shard 0 then shard 1
    [100, 12],   # row 1: shard 1 then shard 0
    [3, 3],      # row 2: exact cross-shard tie (3 vs 67 -> left tie-break 3)
    [64, 127],   # row 3: shard boundary tokens
]
for b in range(BATCH):
    for s in range(DRAFTS):
        w = expected_winners[b][s]
        draft_logits[b, s, w] = 4.00
        draft_logits[b, s, (w + 1) % VOCAB] = 3.95
# Exact cross-shard tie on row 2
draft_logits[2, 0, 67] = 4.00
draft_logits[2, 1, 67] = 4.00

params = torch.zeros((CAPACITY, 6), dtype=torch.float32)
params[:, 0] = torch.tensor([0.0, 0.0, -0.5, 0.0])  # all temperature <= 0
params[:, 1] = 1.0  # top_p
params[:, 2] = 0.0  # min_p
params[:, 3] = 1.0  # repetition_penalty

# Run across 4 distinct RNG seeds and verify 100% deterministic argmax + one-hot Q + shard masses
draft_probs_by_rank = [torch.zeros((BATCH, DRAFTS, LOCAL), dtype=torch.float32) for _ in range(WORLD)]
draft_tokens_all = torch.zeros((BATCH, DRAFTS), dtype=torch.int64)
draft_valid_all = torch.zeros((BATCH, DRAFTS), dtype=torch.bool)
draft_masses_by_rank = [torch.zeros((BATCH, DRAFTS, BLOCKS), dtype=torch.float32) for _ in range(WORLD)]

for seed_shift in (0, 1000, 99999, 777777):
    seeds = torch.tensor([1 + seed_shift, 2 + seed_shift, 3 + seed_shift, 4 + seed_shift], dtype=torch.int64)
    for step in range(DRAFTS):
        p_shards, v_shards, t_shards, m_shards, c_shards = run_sharded_distribution(
            draft_logits, params, sample=True, step=step, seeds=seeds,
        )
        for rank in range(WORLD):
            assert torch.equal(v_shards[rank][:, step], torch.ones((BATCH,), dtype=torch.bool))
            expected_t = torch.tensor([expected_winners[b][step] for b in range(BATCH)], dtype=torch.int64)
            assert torch.equal(t_shards[rank][:, step], expected_t), (
                f"greedy draft perturbed by noise: seed_shift={seed_shift} step={step} "
                f"got={t_shards[rank][:, step].tolist()} expected={expected_t.tolist()}"
            )
            # Check exact one-hot Q on each shard
            for b in range(BATCH):
                w = expected_winners[b][step]
                row_q = p_shards[rank][b, step]
                expected_q = torch.zeros((LOCAL,), dtype=torch.float32)
                if rank * LOCAL <= w < (rank + 1) * LOCAL:
                    expected_q[w - rank * LOCAL] = 1.0
                assert torch.equal(row_q, expected_q), (
                    f"non-one-hot greedy Q: rank={rank} b={b} step={step} sum={row_q.sum().item()}"
                )
                # Confidence stays finite in (0, 1] reflecting unscaled softmax sharpness
                assert 0.0 < float(c_shards[rank][b, step]) <= 1.0
        # Global shard mass sum == 1.0
        global_mass = sum(m_shards[r][:, step].sum(dim=-1) for r in range(WORLD))
        assert torch.allclose(global_mass, torch.ones((BATCH,), dtype=torch.float32), atol=1e-6)
        if seed_shift == 0:
            for rank in range(WORLD):
                draft_probs_by_rank[rank][:, step] = p_shards[rank][:, step]
                draft_masses_by_rank[rank][:, step] = m_shards[rank][:, step]
            draft_tokens_all[:, step] = t_shards[0][:, step]
            draft_valid_all[:, step] = v_shards[0][:, step]

# --- Test 2: End-to-end greedy block verification (matching logits => 100% accepted; mismatch => exact target) ---
target_logits = torch.full((BATCH, WIDTH, VOCAB), -2.0, dtype=torch.float32)
target_logits[:, :DRAFTS, :] = draft_logits
# Bonus token winners at position DRAFTS (pos=2)
bonus_winners = [19, 88, 65, 2]
for b in range(BATCH):
    target_logits[b, DRAFTS, bonus_winners[b]] = 5.0
# Force genuine target disagreement on row 3 at step 1 (draft picked 127, target wants 42)
target_logits[3, 1, 42] = 6.0

t_probs_by_rank, t_valid_shards, _, t_masses_by_rank, _ = run_sharded_distribution(
    target_logits, params, sample=False,
)

# Run _selected_records + _correction_tiles + _correction_records + _complete_block
sel_words = 4 * 4  # multiple of 4, >= WIDTH (shared WORDS stride for Selected and Residual)
res_words = sel_words
sel_summaries = []
res_summaries = []
dummy = torch.zeros((1,), dtype=torch.int32)
slots = torch.arange(BATCH, dtype=torch.int32)
generations = torch.full((BATCH,), 7, dtype=torch.int64)
live_rows = torch.tensor([BATCH], dtype=torch.int32)
req_gen = torch.full((CAPACITY,), 7, dtype=torch.int64)
status = torch.full((CAPACITY,), RUNNING, dtype=torch.int32)
seeds_v = torch.tensor([111, 222, 333, 444], dtype=torch.int64)
rng_gen = torch.full((CAPACITY,), 7, dtype=torch.int64)
rng_off = torch.zeros((CAPACITY,), dtype=torch.int64)

for rank in range(WORLD):
    v_off = torch.tensor([rank * LOCAL], dtype=torch.int32)
    sel_sum = torch.zeros((BATCH, sel_words), dtype=torch.float32)
    _selected_records[(BATCH,)](
        v_off, t_probs_by_rank[rank], draft_probs_by_rank[rank], draft_tokens_all,
        dummy, t_masses_by_rank[rank], draft_masses_by_rank[rank], sel_sum,
        dummy, dummy, dummy,
        LOCAL=LOCAL, WIDTH=WIDTH, BLOCKS=BLOCKS, PAD=max(1, BLOCKS), WORDS=sel_words,
        PRECOMPUTED_MASSES=True, HAS_LIMITS=False, HAS_INDICES=False,
    )
    sel_summaries.append(sel_sum)

selected_gathered = torch.stack(sel_summaries, dim=1).contiguous()

for rank in range(WORLD):
    v_off = torch.tensor([rank * LOCAL], dtype=torch.int32)
    corr_partials = torch.zeros((BATCH * WIDTH, 3, BLOCKS), dtype=torch.float32)
    _correction_tiles[(BLOCKS, BATCH, 1)](
        v_off, t_probs_by_rank[rank], draft_probs_by_rank[rank], selected_gathered,
        corr_partials, dummy, seeds_v, rng_gen, rng_off, slots, generations, dummy, dummy,
        CAPACITY=CAPACITY, LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=WIDTH, POS_PAD=4,
        WORLD=WORLD, RANK_PAD=WORLD, BLOCKS=BLOCKS, BLOCK=BLOCK,
        HAS_LIMITS=False, WORDS=sel_words, HAS_INDICES=False,
    )
    res_sum = torch.zeros((BATCH * WIDTH, res_words), dtype=torch.float32)
    _correction_records[(BATCH * WIDTH,)](
        corr_partials, res_sum, BLOCKS=BLOCKS, PAD=max(1, BLOCKS), WORDS=res_words,
    )
    res_summaries.append(res_sum)

residual_gathered = torch.stack(res_summaries, dim=1).contiguous()
out_tokens = torch.zeros((BATCH, WIDTH), dtype=torch.int64)
out_count = torch.zeros((BATCH,), dtype=torch.int32)
out_accepted = torch.zeros((BATCH,), dtype=torch.int32)
out_offered = torch.zeros((BATCH,), dtype=torch.int32)
out_valid = torch.zeros((BATCH,), dtype=torch.bool)
out_inc = torch.zeros((BATCH,), dtype=torch.int64)
out_surv = torch.zeros((BATCH, WIDTH - 1), dtype=torch.float32)

_complete_block[(BATCH,)](
    selected_gathered, residual_gathered, draft_tokens_all, draft_valid_all, t_valid_shards[0],
    dummy, slots, generations, live_rows, req_gen, status, seeds_v, rng_gen, rng_off,
    out_tokens, out_count, out_accepted, out_offered, out_valid, out_inc, out_surv,
    WIDTH=WIDTH, WORLD=WORLD, RANK_PAD=WORLD, CAPACITY=CAPACITY, BATCH=BATCH, VOCAB=VOCAB,
    RUNNING=RUNNING, RESERVATION=WIDTH, HAS_LIMITS=False, WORDS=sel_words, SURVIVAL=True, POSITIONS=4,
)

assert out_valid.all(), f"verification invalid: {out_valid.tolist()}"
# Rows 0, 1, 2 had identical draft/target logits -> 100% accepted (2 drafts + bonus token = 3 emitted)
assert out_accepted[:3].tolist() == [2, 2, 2], f"spurious greedy rejections: {out_accepted.tolist()}"
assert out_count[:3].tolist() == [3, 3, 3]
for b in range(3):
    assert out_tokens[b].tolist() == [expected_winners[b][0], expected_winners[b][1], bonus_winners[b]]
# Row 3 matched step 0 (64) and disagreed at step 1 (draft 127 vs target 42) -> 1 accepted, emits [64, 42]
assert out_accepted[3].item() == 1
assert out_count[3].item() == 2
assert out_tokens[3, :2].tolist() == [64, 42]

# --- Test 3: _score_tiles_markov_batched greedy (temp=0.0) ---
emb = torch.zeros((VOCAB, RANK), dtype=torch.bfloat16)
emb[:, 0] = 1.0
head_full = torch.zeros((VOCAB, RANK), dtype=torch.bfloat16)
# Add a +2.0 Markov transition boost to a specific token per shard to verify bias + greedy argmax
head_full[25, 0] = 2.0
head_shards = [head_full[:LOCAL].contiguous(), head_full[LOCAL:].contiguous()]
base_m = torch.zeros((BATCH, DRAFTS, VOCAB), dtype=torch.float32)
base_m[:, 0, 26] = 1.95  # without Markov boost 26 wins; with +2.0 bias token 25 wins by 0.05 (tight!)
pending = torch.zeros((BATCH,), dtype=torch.int64)
p_m, v_m, t_m, m_m, _ = run_sharded_distribution(
    base_m, params, sample=True, step=0, markov_batched=True,
    embedding=emb, head_shards=head_shards, pending=pending,
)
assert v_m[0][:, 0].all()
assert t_m[0][:, 0].tolist() == [25] * BATCH, f"markov_batched greedy failed: {t_m[0][:, 0].tolist()}"
assert torch.equal(p_m[0][:, 0, 25], torch.ones((BATCH,), dtype=torch.float32))
assert float(p_m[1][:, 0].abs().max()) == 0.0

# --- Test 4: Positive temperature control stays stochastic (softmax Q, non-one-hot) ---
params_stoch = params.clone()
params_stoch[:, 0] = 1.0
p_s, v_s, _, m_s, _ = run_sharded_distribution(draft_logits, params_stoch, sample=True, step=0)
assert v_s[0][:, 0].all()
# Under temp=1.0 with 4.00 vs 3.95 logits, max probability must be strictly < 0.9
assert float(p_s[0][0, 0].max()) < 0.9
assert torch.allclose(sum(m_s[r][:, 0].sum(dim=-1) for r in range(WORLD)), torch.ones((BATCH,)), atol=1e-5)

print("ALL GREEDY VOCAB SAMPLING TESTS PASSED")
"""


def test_vocab_sampling_greedy_zero_temperature_no_gumbel_and_onehot_q():
    """Verify greedy (temperature <= 0) draft sampling omits Gumbel noise and emits one-hot Q."""
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    res = subprocess.run([sys.executable, "-c", _INTERPRET_SCRIPT], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "ALL GREEDY VOCAB SAMPLING TESTS PASSED" in res.stdout

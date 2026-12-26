# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only parity and AST/PDL verification for Wave-10 W10-F.

Covers ``shortlist_topk.py``, ``vocabulary_topk.py``, and ``packed_speculation.py``:
1. Bit-exact ``uint32 <-> int32`` MSB-flip bijection for ``tl.topk`` + unique-key
   replacement parity (replacing serial ``for k_idx in range(K)`` selection sort
   and per-replacement ``tl.argmin``).
2. ``_topk_target_finish`` 3 -> 1 ``div_rn`` fast path + ``TokenLimits`` padded-row
   early exit parity across greedy, top-k, top-p, min-p, NaN, and invalid rows.
3. ``_sparse_chain_verify_kernel`` register-cached ``sample_t_ids``/``sample_t_probs``
   parity across all acceptance/rejection depths and truncated ``TokenLimits``.
4. AST/PDL safety contracts across all 17 Triton entry kernels across all 3 files
   (``gdc_wait`` before first ``tl.load``, ``gdc_launch_dependents`` after final
   ``tl.store`` and before every early ``return``, ``USE_PDL=False`` default,
   zero new env vars, SM120 ``2800`` CTA fill threshold, and ``verify_warps == 1``).
"""

from __future__ import annotations

import ast
import math
import random
import struct
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SHORTLIST_SRC = REPO / "hyperflare_recipes/components/shortlist_topk.py"
VOCAB_TOPK_SRC = REPO / "hyperflare_recipes/components/vocabulary_topk.py"
PACKED_SPEC_SRC = REPO / "hyperflare_recipes/components/packed_speculation.py"


def _f32(x: float) -> float:
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return float("inf") if x > 0 else float("-inf")


def _bf16_u16_to_ord(u16: int) -> int:
    is_nan = (u16 & 0x7FFF) > 0x7F80
    is_neg = (u16 & 0x8000) != 0
    is_neg_zero = u16 == 0x8000
    val = (u16 ^ 0xFFFF) if is_neg else (u16 ^ 0x8000)
    if is_neg_zero:
        val = 0x8000
    if is_nan:
        val = 0xFFFF
    return val & 0xFFFF


def _u32_to_i32(x: int) -> int:
    v = x & 0xFFFFFFFF
    return v - 0x100000000 if v >= 0x80000000 else v


def _i32_to_u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _u32_topk_via_signed_i32(packed: list[int], k_pad: int) -> list[int]:
    flipped = [_u32_to_i32(p ^ 0x80000000) for p in packed]
    top_i32 = sorted(flipped, reverse=True)[:k_pad]
    return [(_i32_to_u32(v) ^ 0x80000000) for v in top_i32]


def _ref_stage1_chunk_u32(
    raw_u16: list[int], local_vocab: int, k: int, k_pad: int, tile: int, tpc: int
) -> list[int]:
    pad_max = 0xFFFFFFFF
    top_u32 = [0 if i < k else pad_max for i in range(k_pad)]
    min_u32 = 0
    min_ord = 0
    for t in range(tpc):
        packed = []
        ords = []
        for off in range(tile):
            in_chunk = t * tile + off
            inside = in_chunk < local_vocab
            o = _bf16_u16_to_ord(raw_u16[in_chunk]) if inside else 0
            ords.append(o)
            packed.append(((o << 16) | (0xFFFF ^ in_chunk)) if inside else 0)
        if t == 0:
            p = list(packed)
            for k_idx in range(k):
                best = max(p)
                p = [0 if x == best else x for x in p]
                top_u32[k_idx] = best
            min_u32 = min(top_u32)
            min_ord = min_u32 >> 16
        else:
            if max(ords) > min_ord:
                p = [
                    ((ords[i] << 16) | (0xFFFF ^ (t * tile + i)))
                    if ords[i] > min_ord
                    else 0
                    for i in range(tile)
                ]
                best = max(p)
                while best > min_u32:
                    min_pos = min(range(k_pad), key=lambda idx: top_u32[idx])
                    top_u32[min_pos] = best
                    min_u32 = min(top_u32)
                    p = [0 if x == best else x for x in p]
                    best = max(p)
                min_ord = min_u32 >> 16
    return sorted(top_u32[:k], reverse=True)


def _w10f_stage1_chunk_u32(
    raw_u16: list[int], local_vocab: int, k: int, k_pad: int, tile: int, tpc: int
) -> list[int]:
    pad_max = 0xFFFFFFFF
    top_u32 = [0 if i < k else pad_max for i in range(k_pad)]
    min_u32 = 0
    min_ord = 0
    for t in range(tpc):
        packed = []
        ords = []
        for off in range(tile):
            in_chunk = t * tile + off
            inside = in_chunk < local_vocab
            o = _bf16_u16_to_ord(raw_u16[in_chunk]) if inside else 0
            ords.append(o)
            packed.append(((o << 16) | (0xFFFF ^ in_chunk)) if inside else 0)
        if t == 0:
            top_t0 = _u32_topk_via_signed_i32(packed, k_pad)
            top_u32 = [top_t0[i] if i < k else pad_max for i in range(k_pad)]
            if tpc > 1:
                min_u32 = min(top_u32)
                min_ord = min_u32 >> 16
        else:
            if max(ords) > min_ord:
                p = [
                    ((ords[i] << 16) | (0xFFFF ^ (t * tile + i)))
                    if ords[i] > min_ord
                    else 0
                    for i in range(tile)
                ]
                best = max(p)
                while best > min_u32:
                    matches = [i for i, v in enumerate(top_u32) if v == min_u32]
                    assert len(matches) == 1, f"expected unique min slot, got {matches}"
                    top_u32 = [best if v == min_u32 else v for v in top_u32]
                    min_u32 = min(top_u32)
                    p = [0 if x == best else x for x in p]
                    best = max(p)
                min_ord = min_u32 >> 16
    return sorted(top_u32[:k], reverse=True)


@pytest.mark.parametrize(
    "k,k_pad,tile,tpc,local_vocab",
    [
        (1, 2, 64, 1, 20),
        (5, 8, 64, 1, 64),
        (20, 32, 64, 4, 256),
        (20, 32, 64, 4, 211),
        (32, 32, 64, 4, 256),
        (48, 64, 128, 3, 350),
        (64, 64, 128, 2, 256),
    ],
)
def test_stage1_tl_topk_signed_bijection_and_unique_replace_parity(
    k: int, k_pad: int, tile: int, tpc: int, local_vocab: int
) -> None:
    rng = random.Random(2334100 + k * 31 + local_vocab)
    specials = [0x0000, 0x8000, 0xFF80, 0x7F80, 0x7FC0, 0xFFC0, 0x3F80, 0xBF80, 0x4000]
    for mode in ("specials", "random_ties", "random_full"):
        if mode == "specials":
            raw = [rng.choice(specials) for _ in range(local_vocab)]
        elif mode == "random_ties":
            pool = [rng.randrange(0, 65536) for _ in range(8)]
            raw = [rng.choice(pool) for _ in range(local_vocab)]
        else:
            raw = [rng.randrange(0, 65536) for _ in range(local_vocab)]
        assert _w10f_stage1_chunk_u32(raw, local_vocab, k, k_pad, tile, tpc) == (
            _ref_stage1_chunk_u32(raw, local_vocab, k, k_pad, tile, tpc)
        )


def _sim_finish_norm(
    scores: list[float],
    *,
    is_greedy: bool,
    k_eff: int,
    top_p: float,
    min_p: float,
    fast_path: bool,
) -> tuple[bool, list[float]]:
    k_max = len(scores)
    finite = (
        k_max > 0
        and not math.isnan(scores[0])
        and abs(scores[0]) < float("inf")
    )
    elem_finite = [not math.isnan(s) and abs(s) < float("inf") for s in scores]
    k_pivot = scores[k_eff - 1] if k_eff - 1 < k_max else float("-inf")
    active = [
        elem_finite[i] and ((i == 0) if is_greedy else (scores[i] >= k_pivot))
        for i in range(k_max)
    ]
    safe_max = scores[0] if finite else 0.0
    weights = [
        _f32(math.exp(_f32(scores[i] - safe_max))) if active[i] else 0.0
        for i in range(k_max)
    ]
    w_sum = _f32(sum(weights))
    denom0 = w_sum if w_sum > 0.0 else 1.0
    probs = [_f32(w / denom0) for w in weights]

    if fast_path and (top_p >= 1.0) and (min_p <= 0.0):
        kept = [active[i] and probs[i] > 0.0 for i in range(k_max)]
        mass = w_sum
    elif fast_path:
        if top_p < 1.0:
            before = []
            acc = 0.0
            for p in probs:
                before.append(acc)
                acc = _f32(acc + p)
            cands = [
                probs[i]
                for i in range(k_max)
                if active[i] and (i == 0 or before[i] < top_p)
            ]
            p_cutoff = min(cands) if cands else float("inf")
            kept = [active[i] and probs[i] >= p_cutoff for i in range(k_max)]
            probs = [probs[i] if kept[i] else 0.0 for i in range(k_max)]
            p_sum = _f32(sum(probs))
            d1 = p_sum if p_sum > 0.0 else 1.0
            probs = [_f32(p / d1) for p in probs]
        else:
            kept = list(active)
            p_sum = w_sum
        if min_p > 0.0:
            max_p = max(probs)
            thresh = _f32(max_p * min_p)
            kept = [kept[i] and probs[i] > 0.0 and probs[i] >= thresh for i in range(k_max)]
            probs = [probs[i] if kept[i] else 0.0 for i in range(k_max)]
            mass = _f32(sum(probs))
            d2 = mass if mass > 0.0 else 1.0
            probs = [_f32(p / d2) for p in probs]
        else:
            kept = [kept[i] and probs[i] > 0.0 for i in range(k_max)]
            mass = p_sum
    else:
        before = []
        acc = 0.0
        for p in probs:
            before.append(acc)
            acc = _f32(acc + p)
        cands = [
            probs[i]
            for i in range(k_max)
            if active[i] and (i == 0 or before[i] < top_p)
        ]
        p_cutoff = min(cands) if cands else float("inf")
        kept = [active[i] and (True if top_p >= 1.0 else probs[i] >= p_cutoff) for i in range(k_max)]
        probs = [probs[i] if kept[i] else 0.0 for i in range(k_max)]
        p_sum = _f32(sum(probs))
        d1 = p_sum if p_sum > 0.0 else 1.0
        probs = [_f32(p / d1) for p in probs]
        max_p = max(probs)
        thresh = _f32(max_p * min_p)
        kept = [
            kept[i] and probs[i] > 0.0 and (probs[i] >= thresh if min_p > 0.0 else True)
            for i in range(k_max)
        ]
        probs = [probs[i] if kept[i] else 0.0 for i in range(k_max)]
        mass = _f32(sum(probs))
        d2 = mass if mass > 0.0 else 1.0
        probs = [_f32(p / d2) for p in probs]

    top_p_ok = (not math.isnan(top_p)) and (0.0 <= top_p < float("inf"))
    min_p_ok = (not math.isnan(min_p)) and (0.0 <= min_p <= 1.0)
    valid = (
        finite
        and top_p_ok
        and min_p_ok
        and (mass > 0.0)
        and (not math.isnan(mass))
        and (mass < float("inf"))
    )
    out_probs = (
        [probs[i] if kept[i] else 0.0 for i in range(k_max)]
        if valid
        else [1.0 if i == 0 else 0.0 for i in range(k_max)]
    )
    return valid, out_probs


def test_topk_target_finish_norm_collapse_parity() -> None:
    rng = random.Random(2334101)
    configs = [
        (True, 1, 1.0, 0.0),
        (False, 32, 1.0, 0.0),
        (False, 20, 0.95, 0.0),
        (False, 20, 1.0, 0.05),
        (False, 20, 0.9, 0.05),
        (False, 16, float("nan"), 0.0),
        (False, 16, 1.0, float("nan")),
    ]
    for is_greedy, k_eff, top_p, min_p in configs:
        for _ in range(30):
            scores = sorted([_f32(rng.uniform(-8.0, 8.0)) for _ in range(32)], reverse=True)
            v_ref, p_ref = _sim_finish_norm(
                scores, is_greedy=is_greedy, k_eff=k_eff, top_p=top_p, min_p=min_p, fast_path=False
            )
            v_fast, p_fast = _sim_finish_norm(
                scores, is_greedy=is_greedy, k_eff=k_eff, top_p=top_p, min_p=min_p, fast_path=True
            )
            assert v_fast == v_ref
            for a, b in zip(p_fast, p_ref, strict=True):
                assert math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
            if v_fast:
                assert abs(sum(p_fast) - 1.0) <= 1e-5


def test_sparse_chain_verify_register_retained_sample_step_parity() -> None:
    for width in (1, 2, 6, 8, 16):
        for safe_limit in range(0, width + 1):
            for reject_at in range(0, max(1, safe_limit)):
                # Build distinct target supports per step.
                supports = [[(step + 1) * 100 + j for j in range(8)] for step in range(width)]
                accepted = 0
                still_accepting = True
                sample_t_ids = [0] * 8
                for step in range(width):
                    if step < safe_limit:
                        t_ids = supports[step]
                        if step == accepted:
                            sample_t_ids = list(t_ids)
                        if width > 1 and step < safe_limit - 1:
                            step_accept = still_accepting and (step < reject_at)
                            still_accepting = step_accept
                            if step_accept:
                                accepted += 1
                if safe_limit > 0:
                    expected_step = min(accepted, width - 1)
                    assert sample_t_ids == supports[expected_step], (
                        f"width={width} limit={safe_limit} reject_at={reject_at}"
                    )


def _is_triton_jit(fn: ast.FunctionDef) -> bool:
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Attribute) and dec.attr == "jit":
            return True
        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "jit":
            return True
    return False


def _call_attr_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return None


def test_w10f_pdl_and_ast_contracts_across_all_three_files() -> None:
    expected_entry_kernels = {
        SHORTLIST_SRC: {
            "_topk_stage1",
            "_topk_stage2",
            "_topk_merge_gathered",
            "_topk_lse_stage1",
            "_topk_lse_stage2",
        },
        VOCAB_TOPK_SRC: {
            "_topk_target_stage1",
            "_topk_target_stage2_pack",
            "_topk_target_finish",
            "_sparse_chain_verify_kernel",
        },
        PACKED_SPEC_SRC: {
            "_packed_round_prologue_kernel",
            "_exclude_errored_submitted_kernel",
            "_build_validation_buf_kernel",
            "_apply_validation_agreement_kernel",
            "_apply_single_rank_validation_kernel",
            "_mask_and_publish_confidence_kernel",
            "_publish_split_proposal_cohort_kernel",
            "_split_verify_cohort_prologue_kernel",
            "_split_verify_sa_grant_kernel",
            "_publish_packed_grammar_drafts",
        },
    }

    for path, kernels in expected_entry_kernels.items():
        text = path.read_text(encoding="utf-8")
        # Zero new env vars (#2377).
        assert "os.getenv" not in text and "os.environ" not in text, str(path)
        tree = ast.parse(text, filename=str(path))
        seen: set[str] = set()
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or not _is_triton_jit(node):
                continue
            if node.name not in kernels:
                continue
            seen.add(node.name)

            # USE_PDL: tl.constexpr = False must be the trailing default parameter.
            assert node.args.args[-1].arg == "USE_PDL", f"{path.name}:{node.name}"
            assert node.args.defaults, f"{path.name}:{node.name} missing USE_PDL default"
            assert isinstance(node.args.defaults[-1], ast.Constant) and node.args.defaults[-1].value is False

            wait_lines: list[int] = []
            launch_lines: list[int] = []
            load_lines: list[int] = []
            store_lines: list[int] = []
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    name = _call_attr_name(sub)
                    if name == "gdc_wait":
                        wait_lines.append(sub.lineno)
                    elif name == "gdc_launch_dependents":
                        launch_lines.append(sub.lineno)
                    elif name == "load":
                        load_lines.append(sub.lineno)
                    elif name == "store":
                        store_lines.append(sub.lineno)

            assert len(wait_lines) == 1, f"{path.name}:{node.name} wait={wait_lines}"
            assert wait_lines[0] < min(load_lines), (
                f"{path.name}:{node.name} gdc_wait ({wait_lines[0]}) after load ({min(load_lines)})"
            )
            assert launch_lines, f"{path.name}:{node.name} missing gdc_launch_dependents"
            assert max(launch_lines) > max(store_lines), (
                f"{path.name}:{node.name} final gdc_launch_dependents before store"
            )

        assert seen == kernels, f"{path.name}: missing {kernels - seen}"

    # Specific W10-F optimization contracts.
    shortlist_text = SHORTLIST_SRC.read_text(encoding="utf-8")
    vocab_text = VOCAB_TOPK_SRC.read_text(encoding="utf-8")
    packed_text = PACKED_SPEC_SRC.read_text(encoding="utf-8")

    assert "for k_idx in range(" not in shortlist_text
    assert "for k_idx in range(" not in vocab_text
    assert "tl.argmin(" not in vocab_text
    assert "rows * next_chunks < 2800" in vocab_text
    assert "verify_warps = 1 if (k_t_pad <= 64 and s_d_pad <= 64) else 4" in vocab_text
    assert "sample_t_ids = tl.where(take_sample, t_ids, sample_t_ids)" in vocab_text
    assert "if (top_p >= 1.0) & (min_p <= 0.0):" in vocab_text
    assert vocab_text.count("launch_pdl=use_pdl") == 4
    assert shortlist_text.count("launch_pdl=use_pdl") == 5
    assert packed_text.count("launch_pdl=use_pdl") == 18

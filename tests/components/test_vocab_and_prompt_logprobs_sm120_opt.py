# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU interpreter parity, contract, and offline SM120a AOT audits for vocabulary_logprobs and prompt_logprobs."""

from __future__ import annotations

import inspect
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap

import pytest
import torch

from hyperflare_recipes.components import prompt_logprobs as pl
from hyperflare_recipes.components import vocabulary_logprobs as vl

PTXAS = shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
CUOBJDUMP = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
HAS_CUDA_TOOLS = os.path.isfile(PTXAS) and os.path.isfile(CUOBJDUMP)


def _run_triton_interpret(script: str) -> None:
    prelude = textwrap.dedent(
        """
        import numpy as _np
        import triton.runtime.interpreter as _interp

        # Triton 3.9 CPU interpreter quirk: int1 vector & int1 scalar promotes underlying
        # numpy mask buffer to int32; normalize masks to bool_ inside the interpreter harness.
        _orig_load = _interp._interpreter.load
        _orig_store = _interp._interpreter.store

        def _bool_mask_load(ptrs, mask, other, dtype):
            return _orig_load(ptrs, _np.asarray(mask, dtype=_np.bool_), other, dtype)

        def _bool_mask_store(ptrs, value, mask):
            return _orig_store(ptrs, value, _np.asarray(mask, dtype=_np.bool_))

        _interp._interpreter.load = _bool_mask_load
        _interp._interpreter.store = _bool_mask_store
        """
    )
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", prelude + "\n" + textwrap.dedent(script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"TRITON_INTERPRET=1 subprocess failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def test_contracts_pdl_defaults_and_trailing_signatures():
    """Preserve positional kernel signatures, aligned candidate step, and CPU PDL defaults."""
    assert vl._CANDIDATE_STEP == vl._CANDIDATE_TILE == 512
    assert vl._pdl_kwargs(torch.device("cpu")) == {}
    assert pl._pdl_kwargs(torch.device("cpu")) == {}

    kernels = (
        pl._statistics,
        pl._local_stats,
        pl._global_stats,
        pl._candidates,
        pl._local_candidates,
        pl._finish,
        pl._begin_scoring,
        vl._check_requested,
        vl._statistics,
        vl._local_normalization,
        vl._global_normalization,
        vl._candidates,
        vl._pack,
        vl._finish_single,
        vl._finish,
        vl._check_requested_slice,
        vl._stage_statistics,
        vl._stage_normalization,
        vl._stage_candidates,
        vl._stage_pack,
        vl._finalize_staged_logprobs,
    )
    for kernel in kernels:
        params = list(inspect.signature(kernel.fn).parameters.values())
        assert params[-1].name == "USE_PDL", kernel.fn.__name__
        assert params[-1].default is False, kernel.fn.__name__


def test_prompt_logprobs_pipeline_parity_interpret():
    """Verify full 6-kernel prompt_logprobs reduction (multi-rank, streaming >512 keys, ties, tiny vocab) + _begin_scoring."""
    _run_triton_interpret(
        """
        import torch
        import triton
        from hyperflare_recipes.components import prompt_logprobs as pl
        from ignition.components.completion import MAX_TOP_LOGPROBS

        torch.manual_seed(707)

        # Case 1: Multi-rank TP2 with TILE=64, TILES=20 -> 640 keys (>512) exercising streaming _local_candidates loop!
        world, rows, local, vocab, tile = 2, 3, 1250, 2450, 64
        full = torch.randn((rows, vocab), dtype=torch.bfloat16)
        # 30-way tie straddling the shard boundary at `local` + highest peak in late tile (>512 keys).
        full[0, local - 15 : local + 15] = 12.0
        full[1, vocab - 5 : vocab] = 15.0
        targets = torch.tensor([local, 5, -1], dtype=torch.int32)
        tiles = triton.cdiv(local, tile)
        assert tiles * 32 > 512

        partials_stats = []
        partials_cand = []
        norms = []
        shards = [torch.full((rows, local), -float("inf"), dtype=torch.bfloat16) for _ in range(world)]
        for r in range(world):
            sz = min(local, vocab - r * local)
            shards[r][:, :sz] = full[:, r * local : r * local + sz]
            off = torch.tensor([r * local], dtype=torch.int32)
            stats = torch.zeros((rows, tiles, 2), dtype=torch.float32)
            partial = torch.zeros((rows, 64), dtype=torch.int32)
            pl._statistics[(rows, tiles)](shards[r], stats, vocab, local, off, tiles, tile)
            pl._local_stats[(rows,)](shards[r], targets, stats, partial, vocab, local, off, 0, tiles, triton.next_power_of_2(tiles))
            partials_stats.append(partial)

        gathered_stats = torch.cat(partials_stats, dim=-1).contiguous()
        for r in range(world):
            off = torch.tensor([r * local], dtype=torch.int32)
            norm = torch.zeros((rows, 2), dtype=torch.float32)
            pl._global_stats[(rows,)](gathered_stats, norm, world, triton.next_power_of_2(world))
            norms.append(norm)
            keys = torch.zeros((rows, tiles, 32), dtype=torch.uint64)
            counts = torch.zeros((rows, tiles), dtype=torch.int32)
            partial = torch.zeros((rows, 64), dtype=torch.int32)
            pl._candidates[(rows, tiles)](shards[r], norm, keys, counts, vocab, local, off, tiles, tile)
            pl._local_candidates[(rows,)](
                keys, counts, partial, tiles, triton.next_power_of_2(tiles * 32),
                triton.next_power_of_2(tiles), MAX_TOP_LOGPROBS,
            )
            partials_cand.append(partial)

        gathered_cand = torch.cat(partials_cand, dim=-1).contiguous()
        out = torch.full((1, rows, pl.PROMPT_FIELDS), -7, dtype=torch.int32)
        frame = torch.tensor([0], dtype=torch.int32)
        pl._finish[(rows,)](
            targets, gathered_cand, norms[0], out, frame, vocab, 0, rows,
            world, MAX_TOP_LOGPROBS, triton.next_power_of_2(world * MAX_TOP_LOGPROBS),
            triton.next_power_of_2(world), pl.PROMPT_FIELDS,
        )
        ref = full.float().log_softmax(-1)
        for row in range(rows):
            t = int(targets[row].item())
            if t < 0:
                assert out[0, row, 0].item() == -1
                assert torch.isnan(out[0, row, 1:2].view(torch.float32)).item()
                assert out[0, row, 2].item() == 0
                assert (out[0, row, 3::2] == -1).all()
            else:
                assert out[0, row, 0].item() == t
                assert abs(out[0, row, 1:2].view(torch.float32).item() - ref[row, t].item()) < 5e-5
                assert out[0, row, 2].item() == 1 + int((ref[row] > ref[row, t]).sum().item())
                expected_ids = sorted(range(vocab), key=lambda i: (-float(ref[row, i].item()), i))[:MAX_TOP_LOGPROBS]
                assert out[0, row, 3::2].tolist() == expected_ids

        # Case 2: Tiny vocab (V=15, TILES=1, BLOCK=32) exercising BLOCK<=32 sort path in _local_candidates & _finish!
        tiny_v = 15
        tiny_logits = torch.randn((2, tiny_v), dtype=torch.bfloat16)
        tiny_targets = torch.tensor([0, 14], dtype=torch.int32)
        off0 = torch.tensor([0], dtype=torch.int32)
        t_stats = torch.zeros((2, 1, 2), dtype=torch.float32)
        t_part = torch.zeros((2, 64), dtype=torch.int32)
        t_norm = torch.zeros((2, 2), dtype=torch.float32)
        t_keys = torch.zeros((2, 1, 32), dtype=torch.uint64)
        t_counts = torch.zeros((2, 1), dtype=torch.int32)
        t_out = torch.zeros((1, 2, pl.PROMPT_FIELDS), dtype=torch.int32)
        pl._statistics[(2, 1)](tiny_logits, t_stats, tiny_v, tiny_v, off0, 1, 32)
        pl._local_stats[(2,)](tiny_logits, tiny_targets, t_stats, t_part, tiny_v, tiny_v, off0, 0, 1, 1)
        pl._global_stats[(2,)](t_part, t_norm, 1, 1)
        pl._candidates[(2, 1)](tiny_logits, t_norm, t_keys, t_counts, tiny_v, tiny_v, off0, 1, 32)
        pl._local_candidates[(2,)](t_keys, t_counts, t_part, 1, 32, 1, MAX_TOP_LOGPROBS)
        pl._finish[(2,)](tiny_targets, t_part, t_norm, t_out, frame, tiny_v, 0, 2, 1, MAX_TOP_LOGPROBS, 32, 1, pl.PROMPT_FIELDS)
        t_ref = tiny_logits.float().log_softmax(-1)
        for row in range(2):
            exp = sorted(range(tiny_v), key=lambda i: (-float(t_ref[row, i].item()), i))
            assert t_out[0, row, 3::2].tolist()[:tiny_v] == exp
            assert t_out[0, row, 3::2].tolist()[tiny_v:] == [-1] * (MAX_TOP_LOGPROBS - tiny_v)

        # Case 3: _begin_scoring transitions eligible slot status 2 -> 1 and leaves others untouched.
        slots = torch.tensor([2], dtype=torch.int32)
        epochs = torch.tensor([9], dtype=torch.int64)
        live = torch.tensor([1], dtype=torch.int32)
        gens = torch.tensor([1, 2, 9, 4], dtype=torch.int64)
        budget = torch.tensor([0, 0, 0, 5], dtype=torch.int32)
        status = torch.tensor([2, 2, 2, 2], dtype=torch.int32)
        pl._begin_scoring[(4,)](slots, epochs, live, gens, budget, status)
        assert status.tolist() == [2, 2, 1, 2]
        """
    )


def test_vocabulary_and_staged_logprobs_parity_interpret():
    """Verify vocabulary_logprobs (TP1/TP2 multi-chunk topk + merge + queried IDs) and staged finalize (hoisted dot + contig copy)."""
    _run_triton_interpret(
        """
        import torch
        import triton
        from hyperflare_recipes.components import vocabulary_logprobs as vl
        from ignition.components.completion import (
            CompletionOutputs, LOGPROB_FIELDS, LOGPROB_PAIR_FIELDS,
            MAX_LOGPROB_TOKEN_IDS, MAX_TOP_LOGPROBS,
        )

        torch.manual_seed(808)

        # 1. Multi-rank TP2 with 40-way tie straddling shard boundary, CHUNKS=4 (total=128 > BLOCK=64 -> exercises merge loop!)
        world, batch, width, local = 2, 2, 2, 1200
        vocab = world * local
        full = torch.randn((batch, width, vocab), dtype=torch.bfloat16)
        full[0, 0, local - 20 : local + 20] = 16.0  # 40-way tie crossing shard boundary
        full[0, 1, vocab - 3 : vocab] = 18.0        # peak in trailing partial tile
        shards = [full[:, :, :local].contiguous(), full[:, :, local:].contiguous()]

        comp = CompletionOutputs.allocate((2, 4, 24), device="cpu")
        slots = torch.tensor([2, 0], dtype=torch.int32)
        epochs = torch.tensor([9, 10], dtype=torch.int64)
        live = torch.tensor([2], dtype=torch.int32)
        frame = torch.tensor([0], dtype=torch.int32)
        comp.requested[slots.long()] = 1
        # Slot 2: top-20 mode (count=0); Slot 0: queried token_ids mode (count=4)
        queried = [0, local - 1, local, vocab - 1]
        comp.token_id_counts[0] = len(queried)
        comp.token_ids[0, : len(queried)] = torch.tensor(queried, dtype=torch.int32)
        selected = [[local - 1, vocab - 2], [local + 3, 5]]
        for row, slot in enumerate((2, 0)):
            comp.records[0, slot, 0] = 9 + row
            comp.records[0, slot, 8] = width
            comp.records[0, slot, 16 : 16 + width] = torch.tensor(selected[row], dtype=torch.int64)

        gate = torch.zeros((1,), dtype=torch.int32)
        vl._check_requested[(1,)](comp.requested, slots, live, gate, batch, 4, 16)
        assert gate.item() == 1

        stat_tile, cand_tile, chunks, merge_block = 512, 256, 4, 64
        stat_tiles = triton.cdiv(local, stat_tile)
        cand_tiles = triton.cdiv(local, cand_tile)
        summaries_stats = []
        keys_per_rank = []
        for r in range(world):
            off = torch.tensor([r * local], dtype=torch.int32)
            stats = torch.zeros((batch, width, chunks, 2), dtype=torch.float32)
            summary = torch.zeros((batch * width, vl._SUMMARY), dtype=torch.float32)
            vl._statistics[(batch, width, chunks)](
                shards[r], comp.records, frame, comp.requested, slots, epochs, live, stats, gate, slots,
                local, vocab, off, width, stat_tiles, chunks, 4, 24, stat_tile, False, True,
            )
            vl._local_normalization[(batch, width)](
                comp.records, frame, comp.requested, slots, epochs, live, stats, summary, gate,
                width, chunks, 4, 24, chunks, vl._SUMMARY, False, True,
            )
            summaries_stats.append(summary)

        gathered_stats = torch.stack(summaries_stats, dim=1).reshape(batch * width, world * vl._SUMMARY).contiguous()
        lse = torch.zeros((batch, width), dtype=torch.float32)
        vl._global_normalization[(batch, width)](
            comp.records, frame, comp.requested, slots, epochs, live, gathered_stats, lse, gate,
            width, 4, 24, world, world, vl._SUMMARY,
        )

        summaries_pack = []
        for r in range(world):
            off = torch.tensor([r * local], dtype=torch.int32)
            keys = torch.zeros((batch, width, chunks, 32), dtype=torch.uint64)
            summary = torch.zeros((batch * width, vl._SUMMARY), dtype=torch.float32)
            vl._candidates[(batch, width, chunks)](
                shards[r], comp.records, frame, comp.requested, slots, epochs, live,
                comp.token_id_counts, lse, keys, gate, slots,
                local, vocab, off, width, cand_tiles, chunks, 4, 24, cand_tile, 32, False, True,
            )
            vl._pack[(batch, width)](
                shards[r], comp.records, frame, comp.requested, slots, epochs, live,
                comp.token_id_counts, comp.token_ids, keys, summary, gate, slots,
                local, vocab, off, width, chunks, 4, 24, merge_block, 32,
                MAX_LOGPROB_TOKEN_IDS, vl._SUMMARY, vl._CHOSEN, vl._REQUESTED, False,
            )
            summaries_pack.append(summary)

        gathered_pack = torch.stack(summaries_pack, dim=1).reshape(batch * width, world * vl._SUMMARY).contiguous()
        vl._finish[(batch, width)](
            comp.records, frame, comp.requested, slots, epochs, live,
            comp.token_id_counts, comp.token_ids, gathered_pack, lse, comp.logprobs, gate,
            local, vocab, width, 4, 24, world, vl._SUMMARY, 32,
            triton.next_power_of_2(world * 32), MAX_TOP_LOGPROBS, MAX_LOGPROB_TOKEN_IDS,
            vl._CHOSEN, vl._REQUESTED, comp.token_capacity, LOGPROB_FIELDS, LOGPROB_PAIR_FIELDS,
        )

        ref = full.float().log_softmax(-1)
        # Check slot 2 (top-20, incl. 40-way tie at local-20..local+19 -> lowest 20 IDs win!)
        for col in range(width):
            row_out = comp.logprobs[0, 2, col]
            assert row_out[0].item() == selected[0][col]
            assert abs(row_out[1:2].view(torch.float32).item() - ref[0, col, selected[0][col]].item()) < 5e-5
            got_ids = [row_out[(1 + i) * 2].item() for i in range(MAX_TOP_LOGPROBS)]
            exp_ids = sorted(range(vocab), key=lambda i: (-float(ref[0, col, i].item()), i))[:MAX_TOP_LOGPROBS]
            assert got_ids == exp_ids, f"TP2 top-20 mismatch col={col}"
        # Check slot 0 (queried token_ids)
        for col in range(width):
            row_out = comp.logprobs[0, 0, col]
            assert row_out[0].item() == selected[1][col]
            assert abs(row_out[1:2].view(torch.float32).item() - ref[1, col, selected[1][col]].item()) < 5e-5
            for qi, qtok in enumerate(queried):
                assert row_out[(1 + qi) * 2].item() == qtok
                assert abs(row_out[(1 + qi) * 2 + 1 : (1 + qi) * 2 + 2].view(torch.float32).item() - ref[1, col, qtok].item()) < 5e-5

        # 2. Staged compact logprobs + _finalize_staged_logprobs (draft hit, cache hit w/ dup, and uncached dot product HIDDEN=600)
        hidden_dim = 600  # > 2*256 with tail masking
        s_v, s_b, s_w = 700, 2, 2
        hidden = (torch.randn((s_b * s_w, hidden_dim), dtype=torch.bfloat16) * 0.25).contiguous()
        head_w = (torch.randn((s_v, hidden_dim), dtype=torch.bfloat16) * 0.25).contiguous()
        logits_s = (hidden.float() @ head_w.float().T).to(torch.bfloat16).contiguous()
        s_comp = CompletionOutputs.allocate((2, 4, 24), device="cpu")
        s_slots = torch.tensor([0, 1], dtype=torch.int32)
        s_epochs = torch.tensor([5, 6], dtype=torch.int64)
        s_live = torch.tensor([2], dtype=torch.int32)
        s_frame = torch.tensor([0], dtype=torch.int32)
        s_comp.requested[:2] = 1
        # Row 0 col 0: draft match; Row 0 col 1: uncached chosen token (lowest logit -> exercises hoisted HIDDEN=600 dot!)
        ref_s = logits_s.view(s_b, s_w, s_v).float().log_softmax(-1)
        worst_tok = int(logits_s[1].argmin().item())
        best_tok = int(logits_s[2].argmax().item())
        drafts = torch.tensor([[17], [99]], dtype=torch.int64)
        s_selected = [[17, worst_tok], [best_tok, 3]]
        for r in range(2):
            s_comp.records[0, r, 0] = 5 + r
            s_comp.records[0, r, 8] = s_w
            s_comp.records[0, r, 16 : 16 + s_w] = torch.tensor(s_selected[r], dtype=torch.int64)

        sample_idx = torch.arange(s_b * s_w, dtype=torch.int64)
        s_gate = torch.zeros((1,), dtype=torch.int32)
        vl._check_requested_slice[(1,)](s_comp.requested, s_slots, s_live, s_gate, 0, s_b, 4, 16)
        assert s_gate.item() == 1
        s_stats = torch.zeros((s_b, s_w, 2, 2), dtype=torch.float32)
        s_lse = torch.zeros((s_b, s_w), dtype=torch.float32)
        s_keys = torch.zeros((s_b, s_w, 2, 32), dtype=torch.uint64)
        staged = torch.zeros((s_b, s_w, LOGPROB_FIELDS), dtype=torch.int32)
        lse_out = torch.zeros((s_b, s_w), dtype=torch.float32)
        draft_logits_out = torch.zeros((s_b, 1), dtype=torch.float32)
        vl._stage_statistics[(s_b, s_w, 2)](
            logits_s, s_comp.requested, s_slots, s_live, s_stats, s_gate, sample_idx, 0,
            s_v, s_w, triton.cdiv(s_v, 256), 2, 4, 256, s_b * s_w, True,
        )
        vl._stage_normalization[(s_b, s_w)](
            s_comp.requested, s_slots, s_live, s_stats, s_lse, s_gate, 0, s_w, 2, 4, 2,
        )
        vl._stage_candidates[(s_b, s_w, 2)](
            logits_s, s_comp.requested, s_slots, s_live, s_comp.token_id_counts, s_lse, s_keys, s_gate, sample_idx, 0,
            s_v, s_w, triton.cdiv(s_v, 256), 2, 4, 256, 32, s_b * s_w, True,
        )
        vl._stage_pack[(s_b, s_w)](
            logits_s, s_comp.requested, s_slots, s_live, s_comp.token_id_counts, s_comp.token_ids,
            s_keys, s_lse, staged, lse_out, drafts, draft_logits_out, s_gate, sample_idx, 0,
            s_v, s_w, 2, 4, 64, 32, MAX_TOP_LOGPROBS, MAX_LOGPROB_TOKEN_IDS,
            LOGPROB_FIELDS, LOGPROB_PAIR_FIELDS, s_b * s_w, True, False, True,
        )
        vl._finalize_staged_logprobs[(s_b, s_w)](
            s_comp.records, s_frame, s_comp.requested, s_slots, s_epochs, s_live, s_comp.token_id_counts,
            staged, s_comp.logprobs, s_gate, lse_out, drafts, draft_logits_out, hidden, head_w, sample_idx,
            s_w, 4, 24, MAX_TOP_LOGPROBS, MAX_LOGPROB_TOKEN_IDS, s_comp.token_capacity,
            LOGPROB_FIELDS, LOGPROB_PAIR_FIELDS, hidden_dim, s_b * s_w, False,
        )
        # Verify draft hit (0,0), hoisted dot fallback (0,1) & (1,1), and cached top-20 hit (1,0)
        for r in range(s_b):
            for c in range(s_w):
                tok = s_selected[r][c]
                got_lp = s_comp.logprobs[0, r, c, 1:2].view(torch.float32).item()
                if (r, c) in ((0, 0), (1, 0)):
                    exp_lp = ref_s[r, c, tok].item()
                else:
                    # Uncached fallback computes exact FP32 dot(Hidden, HeadWeight) - lse.
                    exp_lp = float((hidden[r * s_w + c].float() * head_w[tok].float()).sum().item()) - float(lse_out[r, c].item())
                assert abs(got_lp - exp_lp) < 5e-5, f"mismatch at ({r},{c}): got={got_lp} exp={exp_lp}"
                got_ids = [s_comp.logprobs[0, r, c, (1 + i) * 2].item() for i in range(MAX_TOP_LOGPROBS)]
                exp_ids = sorted(range(s_v), key=lambda i: (-float(ref_s[r, c, i].item()), i))[:MAX_TOP_LOGPROBS]
                assert got_ids == exp_ids
        """
    )


@pytest.mark.skipif(not HAS_CUDA_TOOLS, reason="ptxas and cuobjdump required for offline SM120a AOT audit")
def test_sm120a_aot_zero_spills_pdl_and_sass_bounds():
    """Compile modified prompt_logprobs and vocabulary_logprobs kernels AOT for SM120a and assert zero spills, PDL, and SASS bounds."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", 120, 32)
    d16 = lambda n: {(i,): [["tt.divisibility", 16]] for i in range(n)}

    def compile_and_inspect(kernel, sig, consts, *, attrs=None, num_warps=4):
        src = ASTSource(fn=kernel, signature=sig, constexprs=consts, attrs=attrs or {})
        compiled = triton.compile(src, target=target, options={"num_warps": num_warps, "num_stages": 3})
        ptx = compiled.asm["ptx"]
        with tempfile.TemporaryDirectory() as td:
            pfile = os.path.join(td, "k.ptx")
            cfile = os.path.join(td, "k.cubin")
            with open(pfile, "w") as f:
                f.write(ptx)
            err = subprocess.run(
                [PTXAS, "-arch=sm_120a", "-v", pfile, "-o", cfile],
                capture_output=True,
                text=True,
                check=True,
            ).stderr
            regs = int(re.search(r"Used (\d+) registers", err).group(1))
            m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", err)
            spills = tuple(int(x) for x in m_sp.groups()) if m_sp else (0, 0, 0)
            sass = subprocess.run([CUOBJDUMP, "-sass", cfile], capture_output=True, text=True, check=True).stdout
            insns = [l for l in sass.splitlines() if re.match(r"\s*/\*[0-9a-f]+\*/", l)]
            return {
                "regs": regs,
                "spills": spills,
                "sass": len(insns),
                "bar": sum(1 for l in insns if "BAR.SYNC" in l),
                "ldg": sum(1 for l in insns if "LDG." in l),
                "stg": sum(1 for l in insns if "STG." in l),
                "gdc": (ptx.count("griddepcontrol.wait"), ptx.count("griddepcontrol.launch_dependents")),
            }

    # 1. prompt_logprobs kernels
    m_pl_cand = compile_and_inspect(
        pl._candidates,
        {"Logits": "*bf16", "Norm": "*fp32", "Keys": "*u64", "Counts": "*i32", "Offset": "*i32"},
        {"V": 129280, "LOCAL": 129280, "TILES": 127, "TILE": 1024, "USE_PDL": True},
        attrs=d16(5), num_warps=4,
    )
    m_pl_cand_nopdl = compile_and_inspect(
        pl._candidates,
        {"Logits": "*bf16", "Norm": "*fp32", "Keys": "*u64", "Counts": "*i32", "Offset": "*i32"},
        {"V": 129280, "LOCAL": 129280, "TILES": 127, "TILE": 1024, "USE_PDL": False},
        attrs=d16(5), num_warps=4,
    )
    assert m_pl_cand["spills"] == (0, 0, 0) and m_pl_cand["gdc"] == (1, 1) and m_pl_cand_nopdl["gdc"] == (0, 0)
    assert m_pl_cand["regs"] <= 52 and m_pl_cand["bar"] <= 22 and m_pl_cand["sass"] <= 1400

    m_pl_loc = compile_and_inspect(
        pl._local_candidates,
        {"Keys": "*u64", "Counts": "*i32", "Partial": "*i32"},
        {"TILES": 127, "BLOCK": 4096, "COUNT_BLOCK": 128, "TOP": 20, "USE_PDL": True},
        attrs=d16(3), num_warps=4,
    )
    assert m_pl_loc["spills"] == (0, 0, 0) and m_pl_loc["gdc"] == (1, 1)
    assert m_pl_loc["regs"] <= 64 and m_pl_loc["bar"] <= 26 and m_pl_loc["sass"] <= 2700

    m_pl_fin = compile_and_inspect(
        pl._finish,
        {"Targets": "*i32", "Gathered": "*i32", "Norm": "*fp32", "Output": "*i32", "Frame": "*i32", "START": "i32"},
        {"V": 129280, "CAPACITY": 4096, "WORLD": 4, "TOP": 20, "BLOCK": 128, "RANK_BLOCK": 4, "FIELDS": 43, "USE_PDL": True},
        attrs=d16(5), num_warps=1,
    )
    assert m_pl_fin["spills"] == (0, 0, 0) and m_pl_fin["gdc"] == (1, 1) and m_pl_fin["bar"] == 0

    m_pl_lstats = compile_and_inspect(
        pl._local_stats,
        {"Logits": "*bf16", "Targets": "*i32", "Stats": "*fp32", "Partial": "*i32", "Offset": "*i32", "START": "i32"},
        {"V": 129280, "LOCAL": 129280, "TILES": 127, "BLOCK": 128, "USE_PDL": True},
        attrs=d16(5), num_warps=1,
    )
    assert m_pl_lstats["spills"] == (0, 0, 0) and m_pl_lstats["gdc"] == (1, 1) and m_pl_lstats["bar"] == 0

    # 2. vocabulary_logprobs kernels
    m_vl_cand = compile_and_inspect(
        vl._candidates,
        {"Logits": "*bf16", "Records": "*i64", "Frame": "*i32", "Requested": "*i1", "Slots": "*i32", "Epochs": "*i64",
         "Live": "*i32", "Counts": "*i32", "Lse": "*fp32", "Keys": "*u64", "Gate": "*i32", "SampleIndices": "*i64", "Offset": "*i32"},
        {"LOCAL": 32320, "V": 129280, "WIDTH": 1, "TILES": 64, "CHUNKS": 8, "SLOTS": 64, "FIELDS": 4,
         "BLOCK": 512, "CANDIDATES": 32, "HAS_INDICES": False, "HAS_GATE": True, "USE_PDL": True},
        num_warps=4,
    )
    assert m_vl_cand["spills"] == (0, 0, 0) and m_vl_cand["gdc"][0] == 1 and m_vl_cand["gdc"][1] >= 1
    assert m_vl_cand["regs"] <= 68 and m_vl_cand["bar"] <= 20

    m_vl_pack = compile_and_inspect(
        vl._pack,
        {"Logits": "*bf16", "Records": "*i64", "Frame": "*i32", "Requested": "*i1", "Slots": "*i32", "Epochs": "*i64",
         "Live": "*i32", "Counts": "*i32", "TokenIds": "*i32", "Keys": "*u64", "Summary": "*fp32", "Gate": "*i32",
         "SampleIndices": "*i64", "Offset": "*i32"},
        {"LOCAL": 32320, "V": 129280, "WIDTH": 1, "CHUNKS": 32, "SLOTS": 64, "FIELDS": 4, "BLOCK": 512,
         "CANDIDATES": 32, "IDS": 128, "WORDS": 256, "CHOSEN": 64, "REQUESTED": 65, "HAS_INDICES": False, "USE_PDL": True},
        num_warps=4,
    )
    assert m_vl_pack["spills"] == (0, 0, 0) and m_vl_pack["gdc"][0] == 1 and m_vl_pack["gdc"][1] >= 1
    assert m_vl_pack["regs"] <= 52 and m_vl_pack["bar"] <= 36

    m_vl_fin = compile_and_inspect(
        vl._finish,
        {"Records": "*i64", "Frame": "*i32", "Requested": "*i1", "Slots": "*i32", "Epochs": "*i64", "Live": "*i32",
         "Counts": "*i32", "TokenIds": "*i32", "Gathered": "*fp32", "Lse": "*fp32", "Output": "*i32", "Gate": "*i32"},
        {"LOCAL": 32320, "V": 129280, "WIDTH": 1, "SLOTS": 64, "FIELDS": 4, "WORLD": 4, "WORDS": 256, "CANDIDATES": 32,
         "BLOCK": 128, "TOP": 20, "IDS": 128, "CHOSEN": 64, "REQUESTED": 65, "OUTPUT_TOKENS": 8,
         "OUTPUT_FIELDS": 258, "PAIR_FIELDS": 2, "USE_PDL": True},
        num_warps=1,
    )
    assert m_vl_fin["spills"] == (0, 0, 0) and m_vl_fin["gdc"][0] == 1 and m_vl_fin["gdc"][1] >= 1 and m_vl_fin["bar"] == 0

    m_vl_fz_f = compile_and_inspect(
        vl._finalize_staged_logprobs,
        {"Records": "*i64", "Frame": "*i32", "Requested": "*i1", "Slots": "*i32", "Epochs": "*i64", "Live": "*i32",
         "Counts": "*i32", "Staged": "*i32", "Output": "*i32", "Gate": "*i32", "LseOut": "*fp32", "Drafts": "*i64",
         "DraftLogitsOut": "*fp32", "Hidden": "*bf16", "HeadWeight": "*bf16", "SampleIndices": "*i64"},
        {"WIDTH": 8, "SLOTS": 64, "FIELDS": 4, "TOP": 20, "IDS": 128, "OUTPUT_TOKENS": 8, "OUTPUT_FIELDS": 258,
         "PAIR_FIELDS": 2, "HIDDEN_DIM": 5120, "COMPACT_ROWS": 64, "HAS_PRECOMPUTED_CHOSEN": False, "USE_PDL": True},
        num_warps=4,
    )
    assert m_vl_fz_f["spills"] == (0, 0, 0) and m_vl_fz_f["gdc"][0] == 1 and m_vl_fz_f["gdc"][1] >= 1
    assert m_vl_fz_f["bar"] <= 12 and m_vl_fz_f["sass"] <= 420

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and GPU parity tests for B6-201 graph-pool memory reductions:

1. Tap-time 4-stream DSpark auxiliary collapse + pre-head concatenation in
   ``PreparedDecoder.forward`` (releasing 3x ``[T, 4, 5120]`` residuals before
   layers 34..39 and ``self.head``).
2. Zero-copy strided 3D ``draft_probs`` / ``draft_block_scales`` consumption in
   ``PreparedStochasticVerification`` and elimination of split-verify
   ``.contiguous()`` copies (and redundant fused ``F.pad``) in
   ``packed_speculation.py``.
3. Skipping unused ``PreparedMarkov`` construction on fused-Markov rounds in
   ``PreparedParallelDraftRound`` with ``PreparedDraftConfidence`` embedding
   fallback.
4. Folded B6-27 (``#139``) + dead ``scores`` layout pruning on non-fused
   ``bind_logits`` proposal rounds: ``parallel_draft.py`` passes
   ``proposal_logits=None`` when ``sampler.has_source_logits`` is True and
   ``PreparedDraftDistribution.functional()`` drops unused ``scores``,
   ``top_p_workspace``, and ``shortlist_candidates`` from ``self.layout``.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:  # pragma: no cover - CPU cells without torch
    torch = None


REPO_ROOT = Path(__file__).resolve().parents[2]
DECODER_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/decoder.py"
SPECULATION_PATH = REPO_ROOT / "hyperflare_recipes/components/speculation.py"
PACKED_SPEC_PATH = REPO_ROOT / "hyperflare_recipes/components/packed_speculation.py"
PARALLEL_DRAFT_PATH = REPO_ROOT / "hyperflare_recipes/components/parallel_draft.py"
SPLIT_DRAFT_PATH = REPO_ROOT / "hyperflare_recipes/components/split_draft.py"
DRAFT_SAMPLING_PATH = REPO_ROOT / "hyperflare_recipes/components/draft_sampling.py"


def _find_method(tree: ast.AST, cls_name: str, method_name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"{cls_name}.{method_name} not found")


def _find_function(tree: ast.AST, func_name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return node
    raise AssertionError(f"function {func_name} not found")


def _load_prod_strided_3d_tensor():
    """Compile and return the production ``_strided_3d_tensor`` helper without importing torch."""
    spec_src = SPECULATION_PATH.read_text()
    spec_tree = ast.parse(spec_src)
    fn_node = _find_function(spec_tree, "_strided_3d_tensor")
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"torch": SimpleNamespace(Size=tuple)}
    exec(compile(mod, str(SPECULATION_PATH), "exec"), ns)
    return ns["_strided_3d_tensor"]


def _strided_3d_ok(shape: tuple[int, int, int], strides: tuple[int, int, int]) -> bool:
    validator = _load_prod_strided_3d_tensor()
    fake = SimpleNamespace(
        shape=tuple(shape),
        dtype="fp32",
        device="cuda:0",
        stride=lambda: tuple(strides),
    )
    try:
        validator(fake, shape, "fp32", "cuda:0", "draft_probs")
    except ValueError:
        return False
    return True


class GraphPoolSynthesisContractTests(unittest.TestCase):
    """Pure-stdlib static and byte-accounting tests for B6-201."""

    def test_decoder_aux_collapse_runs_at_tap_layers_before_head_and_guards_missing_taps(self) -> None:
        src = DECODER_PATH.read_text()
        tree = ast.parse(src)
        forward = _find_method(tree, "PreparedDecoder", "__call__")
        forward_src = ast.get_source_segment(src, forward) or ""

        # Tap collapse, suffix masking, and torch.cat must occur inside the layer loop,
        # not after self.head(...).
        loop_nodes = [
            node for node in forward.body
            if isinstance(node, ast.For)
            and isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "enumerate"
        ]
        self.assertEqual(len(loop_nodes), 1)
        loop_src = ast.get_source_segment(src, loop_nodes[0]) or ""
        self.assertIn("_mean_four_streams_bf16(incoming[0])", loop_src)
        self.assertIn("torch.where(suffix.live[:, None], part, 0)", loop_src)
        self.assertIn("part = None", loop_src)
        self.assertIn("torch.cat(aux_parts, dim=1)", loop_src)
        self.assertIn("aux_parts = None", loop_src)
        # Local `part` must be dropped before `aux_parts = None` so the final tap slice
        # does not remain live alongside the concatenated auxiliary across self.head.
        self.assertLess(loop_src.index("part = None"), loop_src.index("aux_parts = None"))

        # Post-loop path must not hold aux_inputs or defer _mean_four_streams_bf16 past self.head.
        after_loop_src = forward_src.split(loop_src, 1)[1]
        self.assertNotIn("aux_inputs", forward_src)
        self.assertNotIn("_mean_four_streams_bf16", after_loop_src)
        self.assertIn("were not captured across", after_loop_src)

        # DeepSeek V4.1 byte accounting (H=5120, 4 streams, 3 taps (10, 22, 34), BF16 = 2 B).
        hidden, streams, taps, elem = 5120, 4, 3, 2
        for tokens, expected_saved_mib in ((1536, 225.0), (4096, 600.0)):
            # Before: 3x [T, 4, H] aux_inputs (180/480 MiB) + collapsed parts (45/120 MiB)
            # + torch.cat auxiliary (45/120 MiB) = 270/720 MiB live concurrently with self.head logits.
            # After: only final concatenated auxiliary (45/120 MiB) is live across self.head.
            old_concurrent_head = (
                taps * tokens * streams * hidden * elem
                + taps * tokens * hidden * elem
                + taps * tokens * hidden * elem
            )
            held_after = taps * tokens * hidden * elem
            saved_mib = (old_concurrent_head - held_after) / (1024 * 1024)
            self.assertEqual(saved_mib, expected_saved_mib)

    def test_strided_verify_triton_kernels_and_packed_split_verify_contracts(self) -> None:
        spec_src = SPECULATION_PATH.read_text()
        spec_tree = ast.parse(spec_src)

        # 1. Verify production _strided_3d_tensor accepts slices (including singleton dim-1
        # views with stride (128, 256, 1)) while rejecting overlapping/transposed/broadcast strides.
        _find_function(spec_tree, "_strided_3d_tensor")
        self.assertTrue(_strided_3d_ok((256, 5, 129280), (7 * 129280, 129280, 1)))
        self.assertTrue(_strided_3d_ok((256, 5, 1010), (7 * 1010, 1010, 1)))
        self.assertTrue(_strided_3d_ok((4, 1, 128), (7 * 128, 128, 1)))
        self.assertTrue(_strided_3d_ok((4, 1, 128), (128, 256, 1)))  # [4, 1, 128][:, ::2, :]
        self.assertTrue(_strided_3d_ok((4, 3, 1), (7, 1, 1)))
        self.assertTrue(_strided_3d_ok((4, 0, 128), (0, 128, 1)))
        self.assertFalse(_strided_3d_ok((4, 3, 128), (128, 384, 1)))  # transpose(0, 1)
        self.assertFalse(_strided_3d_ok((4, 128, 3), (384, 1, 128)))  # transpose(1, 2)
        self.assertFalse(_strided_3d_ok((4, 1, 128), (0, 128, 1)))  # broadcast along batch
        self.assertFalse(_strided_3d_ok((4, 3, 128), (383, 128, 1)))  # row overlap by 1 elem
        self.assertTrue(_strided_3d_ok((4, 3, 128), (2 * 256 + 128, 256, 1)))  # exact occupied span

        # Verify run_chunk enforces contiguous dense target_probs (prefix/residual kernels index targets flat).
        run_chunk_fn = _find_method(spec_tree, "PreparedStochasticVerification", "run_chunk")
        run_chunk_src = ast.get_source_segment(spec_src, run_chunk_fn) or ""
        self.assertIn('_tensor(target_probs, (cb, width, vocab), torch.float32, device, "target_probs")', run_chunk_src)

        # 2. All four Triton kernels keep backward-compatible positional signatures,
        # default STRIDED_*=False, do_not_specialize on runtime strides, and evict_first hints.
        kernel_specs = [
            ("_validate_probabilities_blocks", "STRIDED_PROBS", ("probs_row_stride", "probs_col_stride", "scales_row_stride", "scales_col_stride"), True),
            ("_verify_chain_prefix_kernel", "STRIDED_DRAFT", ("draft_row_stride", "draft_col_stride", "scales_row_stride", "scales_col_stride"), False),
            ("_verify_chain_residual_sum_kernel", "STRIDED_DRAFT", ("draft_row_stride", "draft_col_stride", "scales_row_stride", "scales_col_stride"), True),
            ("_verify_chain_residual_sample_kernel", "STRIDED_DRAFT", ("draft_row_stride", "draft_col_stride", "scales_row_stride", "scales_col_stride"), True),
        ]
        for fn_name, flag_name, stride_names, needs_evict in kernel_specs:
            fn = _find_function(spec_tree, fn_name)
            arg_names = [a.arg for a in fn.args.args]
            # Trailing 5 parameters must be STRIDED_* + 4 strides so all legacy positional indices stay fixed.
            self.assertEqual(tuple(arg_names[-5:]), (flag_name, *stride_names), fn_name)
            dec_src = "\n".join(ast.get_source_segment(spec_src, d) or "" for d in fn.decorator_list)
            fn_src = ast.get_source_segment(spec_src, fn) or ""
            self.assertIn("do_not_specialize", dec_src, fn_name)
            for sname in stride_names:
                self.assertIn(f'"{sname}"', dec_src, f"{fn_name} missing {sname} in do_not_specialize")
            if needs_evict:
                self.assertIn('eviction_policy="evict_first"', fn_src, fn_name)

        # Verify positional args 3 (SafeIds), 6 (SampleLimits), 7 (TokenLimits) in _verify_chain_prefix_kernel.
        prefix_fn = _find_function(spec_tree, "_verify_chain_prefix_kernel")
        prefix_args = [a.arg for a in prefix_fn.args.args]
        self.assertEqual((prefix_args[3], prefix_args[6], prefix_args[7]), ("SafeIds", "SampleLimits", "TokenLimits"))

        # 3. Verify packed_speculation.py skips .contiguous() copies on non-VP split verify
        # and skips redundant F.pad when probabilistic_drafts already matches probabilities.shape[1].
        packed_src = PACKED_SPEC_PATH.read_text()
        packed_tree = ast.parse(packed_src)
        fused_call = _find_method(packed_tree, "PreparedPackedSpeculativeRound", "__call__")
        fused_src = ast.get_source_segment(packed_src, fused_call) or ""
        self.assertIn('t_prob_d = getattr(t, "probabilistic_drafts", t.width - 1)', fused_src)
        self.assertIn("prob_pad = max(0, t_prob_d - probabilities.shape[1])", fused_src)
        self.assertIn("if prob_pad:", fused_src)

        split_call = _find_method(packed_tree, "PreparedSplitVerifyRound", "__call__")
        split_src = ast.get_source_segment(packed_src, split_call) or ""
        self.assertNotIn("st.probabilities[:batch, :prop_d].contiguous()", split_src)
        self.assertNotIn("st.probabilities[:batch, :eff_d].contiguous()", split_src)
        self.assertNotIn("st.probability_block_scales[:batch, :prop_d].contiguous()", split_src)
        self.assertNotIn("st.probability_block_scales[:batch, :eff_d].contiguous()", split_src)
        self.assertEqual(split_src.count('if getattr(t, "vocabulary_parallel", False):'), 2)

        # Split-verify copy savings arithmetic for DeepSeek V4.1 (V=129,280, B=256).
        vocab, scale_blocks = 129280, (129280 + 127) // 128
        self.assertEqual(scale_blocks, 1010)
        bf16_d5 = 256 * 5 * vocab * 2
        bf16_d7 = 256 * 7 * vocab * 2
        scales_d5 = 256 * 5 * scale_blocks * 4
        self.assertEqual(bf16_d5 / (1024 * 1024), 315.625)
        self.assertEqual(bf16_d7 / (1024 * 1024), 441.875)
        self.assertEqual(bf16_d5 + scales_d5, 336_128_000)

    def test_parallel_draft_skips_unused_prepared_markov_and_split_draft_fallback(self) -> None:
        pd_src = PARALLEL_DRAFT_PATH.read_text()
        pd_tree = ast.parse(pd_src)
        pd_init = _find_method(pd_tree, "PreparedParallelDraftRound", "__init__")
        pd_init_src = ast.get_source_segment(pd_src, pd_init) or ""
        self.assertIn("self._has_markov_forward = self.draft is not None and o.forwards.markov is not None", pd_init_src)
        self.assertIn("skip_unfused_markov = (", pd_init_src)
        self.assertIn("or skip_unfused_markov", pd_init_src)
        self.assertIn("self.markov is None and not skip_unfused_markov", pd_init_src)

        # Verify shortlisted_selector preserves exact base behavior across all 5 combinations,
        # including vocabulary_parallel=True + draft.recurrent is not None + forwards.markov present.
        sel = SimpleNamespace(prepare_shortlists=lambda *a, **k: None)
        for has_markov_fwd, vp, recurrent, can_fuse in (
            (False, False, None, False),
            (True, False, None, True),   # fused Markov: skip_unfused_markov=True -> None (matches base)
            (True, False, None, False),  # unfused Markov: markov != None -> None (matches base)
            (True, True, None, False),   # VP non-recurrent: PreparedMarkovEmbedding -> None (matches base)
            (True, True, object(), False),  # VP recurrent + markov fwd: markov is None -> keep sel (matches base!)
        ):
            base_markov = None if (not has_markov_fwd or vp) else "m"
            if vp and recurrent is None:
                base_markov = "vp_embed"
            base_shortlist = sel if base_markov is None else None

            skip_unfused = has_markov_fwd and not vp and can_fuse
            new_markov = None if (not has_markov_fwd or vp or skip_unfused) else "m"
            if vp and recurrent is None:
                new_markov = "vp_embed"
            new_shortlist = sel if (new_markov is None and not skip_unfused) else None
            self.assertIs(
                new_shortlist,
                base_shortlist,
                f"shortlisted_selector diverged for {(has_markov_fwd, vp, recurrent is not None, can_fuse)}",
            )

        can_fuse = _find_method(pd_tree, "PreparedParallelDraftRound", "_can_fuse_markov")
        can_fuse_src = ast.get_source_segment(pd_src, can_fuse) or ""
        self.assertIn('getattr(self, "markov", None) is not None', can_fuse_src)
        self.assertIn('getattr(self, "_has_markov_forward", False)', can_fuse_src)

        sd_src = SPLIT_DRAFT_PATH.read_text()
        sd_tree = ast.parse(sd_src)
        sd_init = _find_method(sd_tree, "PreparedDraftConfidence", "__init__")
        sd_init_src = ast.get_source_segment(sd_src, sd_init) or ""
        self.assertIn("owner.weights.draft.markov_embedding", sd_init_src)
        self.assertIn("if source.markov is None", sd_init_src)

    def test_bound_source_logits_skips_dense_staging_and_prunes_dead_scores_layout(self) -> None:
        pd_src = PARALLEL_DRAFT_PATH.read_text()
        ds_src = DRAFT_SAMPLING_PATH.read_text()
        ds_tree = ast.parse(ds_src)

        # PreparedDraftDistribution is the sole has_source_logits owner across hyperflare_recipes/components.
        comp_dir = REPO_ROOT / "hyperflare_recipes/components"
        has_src_files = sorted(
            p.name for p in comp_dir.glob("*.py")
            if "has_source_logits = True" in p.read_text()
        )
        self.assertEqual(has_src_files, ["draft_sampling.py"])

        # parallel_draft skips dense proposal_logits allocation when sampler.has_source_logits.
        self.assertIn("elif sampler.has_source_logits:\n                        proposal_logits = None", pd_src)

        # draft_sampling.functional prunes dead scores/top_p_workspace/shortlist_candidates when
        # _candidate_kernels is present, while keeping probabilities (zeroed by _draft_score_candidates).
        func_fn = _find_method(ds_tree, "PreparedDraftDistribution", "functional")
        func_src = ast.get_source_segment(ds_src, func_fn) or ""
        self.assertIn("elif self._candidate_kernels is not None:", func_src)
        self.assertIn('"probabilities"', func_src)
        self.assertNotIn('"scores"', func_src)

        # draft_sampling.run resolves support batch ref from source_logits when logits is None
        # and fails closed if logits is None without _candidate_kernels.
        run_fn = _find_method(ds_tree, "PreparedDraftDistribution", "run")
        run_src = ast.get_source_segment(ds_src, run_fn) or ""
        self.assertIn("ref = logits if logits is not None else (source_logits if source_logits is not None else shortlist_scores)", run_src)
        self.assertIn("if logits is None:\n                raise ValueError(", run_src)

        # Exact byte accounting for non-fused bind_logits proposal step at B=256, V=129280 FP32:
        # 126.25 MiB (proposal_logits) + 126.25 MiB (pruned scratch["scores"]) = 252.50 MiB.
        plane_bytes = 256 * 129280 * 4
        self.assertEqual(plane_bytes, int(126.25 * 1024 * 1024))
        self.assertEqual(2 * plane_bytes, int(252.50 * 1024 * 1024))


@unittest.skipIf(torch is None, "torch is required for runtime parity tests")
class GraphPoolTorchParityTests(unittest.TestCase):
    """PyTorch CPU/CUDA parity tests for tap-time aux collapse and strided verification."""

    def test_decoder_tap_time_aux_collapse_bitwise_matches_deferred_and_guards_missing(self) -> None:
        from hyperflare_recipes.recipes.deepseek41 import decoder as ds_decoder

        orig_norm = ds_decoder.normalize
        ds_decoder.normalize = lambda x, w, out, eps: out.copy_(x)
        try:
            class FakeTableRequests:
                def __call__(self, metadata):
                    return None

                def commit(self, *args):
                    return None

            tokens, hidden = 8, 64
            g = torch.Generator().manual_seed(19)
            deltas = [torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, generator=g) * 0.25 for _ in range(4)]
            emb = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g)
            live_mask = torch.tensor([True, False, True, True, False, True, False, True])

            def _build_decoder(aux_layers, *, with_suffix: bool):
                head_saw_aux_ready = []

                dec = object.__new__(ds_decoder.PreparedDecoder)
                dec.encoder_only = False
                dec.dfly2_indices = False
                dec.aux_layers = aux_layers
                dec.auxiliary_shape = (tokens, len(aux_layers) * hidden)
                dec.auxiliary_dtype = torch.bfloat16
                dec.index_capture_layers = ()
                dec.engram_consumers = {}
                dec.engram_overlaps = {}
                dec.ffn_engram_overlaps = {}
                dec.engram_projects = {}
                dec.row_shard_dma = False
                dec.row_shard_roce = False
                dec.row_shard_roce_attn = False
                dec.row_shard_attention = False
                dec.staging_shape = None
                dec.layer_staging_shape = None
                dec.compact_head = True
                dec.compact_logits = True
                dec.scoring = None
                dec.vision = None
                dec.mode = "decode"
                dec.window_metadata = lambda m: None
                dec.suffix_window_metadata = lambda m, replay_start=None: None
                dec.table_requests = FakeTableRequests()
                dec.weights = SimpleNamespace(
                    config=SimpleNamespace(decoder_start=None, text={"rms_norm_eps": 1e-6}),
                    norm=torch.ones(hidden, dtype=torch.bfloat16),
                )
                dec.safe_tokens = torch.zeros(tokens, dtype=torch.int64)
                dec.embedding = lambda *, token_ids, num_rows: emb

                def _head(x, row_indices=None):
                    head_saw_aux_ready.append(True)
                    return x[:, :4]

                dec.head = _head

                class FakeLayer:
                    has_image_mask = False

                    def __init__(self, idx):
                        self.idx = idx
                        self.attention = SimpleNamespace(selectors=(None,))
                        self.boundary = (
                            (lambda inc, pm, meta, ind, sel: (
                                SimpleNamespace(metadata=meta, live=live_mask, replay_start=None),
                                None,
                                None,
                            ))
                            if (with_suffix and idx == 1)
                            else None
                        )

                    def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
                        return (incoming[0] + deltas[self.idx],), pre_mix, None, selection

                dec.layers = tuple(FakeLayer(i) for i in range(4))
                meta = SimpleNamespace(
                    token_ids=dec.safe_tokens,
                    positions=torch.arange(tokens, dtype=torch.int64),
                    live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
                    sample_indices=torch.arange(tokens, dtype=torch.int64),
                    lengths=torch.ones(1, dtype=torch.int32),
                )
                return dec, meta, head_saw_aux_ready

            r = [emb[:, None, :].expand(-1, 4, -1).contiguous()]
            for d in deltas:
                r.append(r[-1] + d)

            for with_suffix in (False, True):
                dec, meta, head_called = _build_decoder((1, 2, 3), with_suffix=with_suffix)
                _, _, actual, _ = dec(meta)
                self.assertEqual(head_called, [True])
                expected = torch.cat(
                    [r[i].float().mean(1).bfloat16() for i in (1, 2, 3)], dim=1
                )
                if with_suffix:
                    expected = torch.where(live_mask[:, None], expected, 0)
                self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))

            # Single tap avoids torch.cat and still matches bitwise.
            dec_single, meta_single, _ = _build_decoder((2,), with_suffix=True)
            _, _, single_aux, _ = dec_single(meta_single)
            expected_single = torch.where(live_mask[:, None], r[2].float().mean(1).bfloat16(), 0)
            self.assertTrue(torch.equal(single_aux.view(torch.int16), expected_single.view(torch.int16)))

            # Missing tap fails closed with RuntimeError.
            dec_bad, meta_bad, _ = _build_decoder((1, 99), with_suffix=False)
            with self.assertRaisesRegex(RuntimeError, "were not captured across"):
                dec_bad(meta_bad)
        finally:
            ds_decoder.normalize = orig_norm

    def test_strided_3d_tensor_validator_on_real_tensors(self) -> None:
        from hyperflare_recipes.components.speculation import _strided_3d_tensor

        parent = torch.zeros((8, 7, 128), dtype=torch.float32)
        _strided_3d_tensor(parent, (8, 7, 128), torch.float32, parent.device, "draft_probs")
        sliced = parent[:4, :5]
        self.assertFalse(sliced.is_contiguous())
        _strided_3d_tensor(sliced, (4, 5, 128), torch.float32, parent.device, "draft_probs")

        # Singleton dim-1 tensor sliced with step 2 has stride (128, 256, 1) and occupied span 128 <= s0.
        singleton = torch.zeros((4, 1, 128), dtype=torch.float32)[:, ::2, :]
        _strided_3d_tensor(singleton, (4, 1, 128), torch.float32, parent.device, "draft_probs")

        with self.assertRaisesRegex(ValueError, "draft_probs"):
            _strided_3d_tensor(parent.transpose(1, 2), (8, 128, 7), torch.float32, parent.device, "draft_probs")
        with self.assertRaisesRegex(ValueError, "draft_probs"):
            _strided_3d_tensor(parent.transpose(0, 1), (7, 8, 128), torch.float32, parent.device, "draft_probs")
        expanded = torch.zeros((1, 5, 128), dtype=torch.float32).expand(4, 5, 128)
        with self.assertRaisesRegex(ValueError, "draft_probs"):
            _strided_3d_tensor(expanded, (4, 5, 128), torch.float32, parent.device, "draft_probs")

    def test_strided_direct_cuda_verify_bitwise_matches_contiguous_fp32_and_block_scaled(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for direct-CUDA strided verification parity")
        from ignition.components.sampling import DeviceRequestState, RequestAdmission
        from hyperflare_recipes.components.speculation import (
            MARKOV_SCALE_BLOCK,
            PreparedStochasticVerification,
            SpeculativeRngState,
        )

        dev = torch.device("cuda:0")
        torch.manual_seed(4242)
        max_b, batch, max_d, eff_d, width, vocab = 8, 4, 7, 3, 6, 320
        # Test both full probabilistic (width=4, eff_d=3) and SA point-mass tail (width=6, prob_d=3).
        state = DeviceRequestState.allocate(dev, vocab_size=vocab, capacity=max_b)
        for row in range(batch):
            state.admit(
                row,
                RequestAdmission(
                    generation=5,
                    seed=100 + row,
                    max_new_tokens=32,
                    eos_token_ids=(),
                    top_k=-1,
                ),
                [0],
            )
        rng = SpeculativeRngState.allocate(dev, capacity=max_b)
        rng.generation[:batch].fill_(5)
        rng.target_offset[:batch].fill_(12)
        slots = torch.arange(batch, dtype=torch.int32, device=dev)
        gens = torch.full((batch,), 5, dtype=torch.int64, device=dev)
        live = torch.tensor([batch], dtype=torch.int32, device=dev)
        limits = torch.tensor([6, 4, 5, 2], dtype=torch.int32, device=dev)

        # Parent storage with sentinel garbage in unused trailing draft columns and batch rows.
        parent_fp32 = torch.full((max_b, max_d, vocab), float("nan"), dtype=torch.float32, device=dev)
        active_fp32 = torch.softmax(torch.randn((batch, eff_d, vocab), device=dev) * 1.3, dim=-1)
        parent_fp32[:batch, :eff_d].copy_(active_fp32)
        strided_fp32 = parent_fp32[:batch, :eff_d]
        self.assertFalse(strided_fp32.is_contiguous())

        target = torch.softmax(torch.randn((batch, width, vocab), device=dev) * 1.5, dim=-1).contiguous()
        drafts = torch.randint(0, vocab, (batch, width - 1), dtype=torch.int64, device=dev)
        t_valid = torch.ones((batch, width), dtype=torch.bool, device=dev)
        d_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=dev)

        # 1. FP32 dense + point-mass tail (probabilistic_drafts=eff_d < width - 1)
        ref_op = PreparedStochasticVerification(
            active_fp32.contiguous(), drafts, target, state, slots, gens, live,
            rng=rng, token_limits=limits, probabilistic_drafts=eff_d,
        )
        ref_op.prepare()
        strided_op = PreparedStochasticVerification(
            strided_fp32, drafts, target, state, slots, gens, live,
            rng=rng, token_limits=limits, probabilistic_drafts=eff_d,
        )
        strided_op.prepare()
        self.assertTrue(ref_op.output.valid.all())
        for field in ("token_ids", "accepted_drafts", "proposed_count", "offered_drafts", "valid", "survival"):
            self.assertTrue(
                torch.equal(getattr(strided_op.output, field), getattr(ref_op.output, field)),
                f"FP32 strided mismatch on {field}",
            )

        # 2. Block-scaled BF16 + FP32 scales (both strided slices with NaN sentinels outside slice)
        scale_blocks = (vocab + MARKOV_SCALE_BLOCK - 1) // MARKOV_SCALE_BLOCK
        parent_bf16 = torch.full((max_b, max_d, vocab), float("nan"), dtype=torch.bfloat16, device=dev)
        parent_scales = torch.full((max_b, max_d, scale_blocks), float("nan"), dtype=torch.float32, device=dev)
        raw_logits = torch.randn((batch, eff_d, vocab), device=dev) * 1.4
        shifted = raw_logits - raw_logits.amax(dim=-1, keepdim=True)
        probs = torch.softmax(shifted, dim=-1)
        pad_v = scale_blocks * MARKOV_SCALE_BLOCK
        padded = torch.nn.functional.pad(probs, (0, pad_v - vocab)).view(batch, eff_d, scale_blocks, MARKOV_SCALE_BLOCK)
        bmax = padded.amax(dim=-1).clamp_min(1e-30)
        mant_bf16 = (padded / bmax.unsqueeze(-1)).to(torch.bfloat16).view(batch, eff_d, pad_v)[..., :vocab]
        recon_sum = (mant_bf16.float() * bmax.repeat_interleave(MARKOV_SCALE_BLOCK, dim=-1)[..., :vocab]).sum(dim=-1, keepdim=True)
        scales_norm = (bmax / recon_sum).contiguous()
        parent_bf16[:batch, :eff_d].copy_(mant_bf16)
        parent_scales[:batch, :eff_d].copy_(scales_norm)
        strided_bf16 = parent_bf16[:batch, :eff_d]
        strided_scales = parent_scales[:batch, :eff_d]
        self.assertFalse(strided_bf16.is_contiguous())
        self.assertFalse(strided_scales.is_contiguous())

        ref_bs = PreparedStochasticVerification(
            mant_bf16.contiguous(), drafts, target, state, slots, gens, live,
            rng=rng, token_limits=limits, draft_block_scales=scales_norm.contiguous(),
            probabilistic_drafts=eff_d,
        )
        ref_bs.prepare()
        strided_bs = PreparedStochasticVerification(
            strided_bf16, drafts, target, state, slots, gens, live,
            rng=rng, token_limits=limits, draft_block_scales=strided_scales,
            probabilistic_drafts=eff_d,
        )
        strided_bs.prepare()
        self.assertTrue(ref_bs.output.valid.all())
        for field in ("token_ids", "accepted_drafts", "proposed_count", "offered_drafts", "valid", "survival"):
            self.assertTrue(
                torch.equal(getattr(strided_bs.output, field), getattr(ref_bs.output, field)),
                f"block-scaled strided mismatch on {field}",
            )

        # 3. Functional run with chunk_batch=2 over strided block-scaled inputs.
        chunk_op = PreparedStochasticVerification(
            strided_bf16, drafts, target[:2].contiguous(), state, slots, gens, live,
            rng=rng, token_limits=limits, chunk_batch=2,
            draft_block_scales=strided_scales, probabilistic_drafts=eff_d,
        )
        chunk_op.prepare()
        chunk_op.functional()
        chunk_scratch = {k: torch.empty(s, dtype=dt, device=dev) for k, (s, dt) in chunk_op.layout.items()}
        chunk_out = ref_bs.output.__class__.allocate(batch, width, dev)
        for b0 in (0, 2):
            chunk_op.run_chunk(
                chunk_scratch, strided_bf16, target[b0:b0 + 2].contiguous(), t_valid[b0:b0 + 2].contiguous(),
                row_offset=b0, out=chunk_out, drafts=drafts, draft_valid=d_valid,
                draft_block_scales=strided_scales,
            )
        for field in ("token_ids", "accepted_drafts", "proposed_count", "offered_drafts", "valid", "survival"):
            self.assertTrue(
                torch.equal(getattr(chunk_out, field), getattr(ref_bs.output, field)),
                f"chunk_batch strided mismatch on {field}",
            )

        # Non-contiguous target_probs must be rejected by run_chunk (kernels index target flat).
        wide_target = torch.zeros((2, width + 1, vocab), dtype=torch.float32, device=dev)
        wide_target[:, :width].copy_(target[:2])
        strided_target = wide_target[:, :width]
        self.assertFalse(strided_target.is_contiguous())
        with self.assertRaisesRegex(ValueError, "target_probs"):
            chunk_op.run_chunk(
                chunk_scratch, strided_bf16, strided_target, t_valid[:2].contiguous(),
                row_offset=0, out=chunk_out, drafts=drafts, draft_valid=d_valid,
                draft_block_scales=strided_scales,
            )

    @unittest.skipUnless(
        torch is not None
        and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available(),
        "FLARE_RUN_CUDA_TESTS=1 and CUDA + torch required",
    )
    def test_bound_source_logits_direct_no_dense_staging_or_scores_parity_cuda(self) -> None:
        from ignition.components.sampling import DeviceRequestState, RUNNING
        from hyperflare_recipes.components.draft_sampling import (
            DRAFT_CANDIDATES,
            PreparedDraftDistribution,
        )

        device = torch.device("cuda:0")
        batch, vocab = 8, 1024
        state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=16)
        state.status.fill_(RUNNING)
        state.generation.fill_(1)
        state.parameters.copy_(torch.tensor([1.0, 0.9, 0.0, 1.0, 0.0, 0.0], device=device))
        state.top_k.fill_(32)
        slots = torch.arange(batch, device=device, dtype=torch.int32)
        gens = torch.ones(batch, device=device, dtype=torch.int64)
        live = torch.tensor([batch], device=device, dtype=torch.int32)
        prefix = torch.zeros((batch, 2), device=device, dtype=torch.int64)
        seed = torch.arange(batch, device=device, dtype=torch.int64) + 77
        offset = torch.full((batch,), 4, device=device, dtype=torch.int64)

        gen = torch.Generator(device="cpu").manual_seed(620127)
        src_bf16 = (torch.randn((batch, vocab), generator=gen) * 0.5).to(dtype=torch.bfloat16, device=device)
        bias_f32 = (torch.randn((batch, vocab), generator=gen) * 0.25).to(dtype=torch.float32, device=device)

        for use_bias in (False, True):
            for write_dense in (True, False):
                with self.subTest(use_bias=use_bias, write_dense=write_dense):
                    bias = bias_f32 if use_bias else None
                    dummy_logits = torch.zeros((batch, 1, vocab), dtype=torch.float32, device=device)

                    # Reference: dense FP32 staged logits without bind_logits.
                    ref_sampled = torch.zeros(batch, dtype=torch.int64, device=device)
                    ref = PreparedDraftDistribution(
                        dummy_logits, state, slots, gens, live, prefix,
                        seed=seed, offset=offset, sampled=ref_sampled,
                    )
                    if not write_dense:
                        ref.proposal.bind_support(
                            torch.empty((batch, DRAFT_CANDIDATES), dtype=torch.int64, device=device),
                            torch.empty((batch, DRAFT_CANDIDATES), dtype=torch.float32, device=device),
                            write_dense=False,
                        )
                    ref.prepare()
                    ref.functional(dynamic_inputs=True)

                    # Bound direct source_logits path (with logits=None and pruned layout).
                    got_sampled = torch.zeros(batch, dtype=torch.int64, device=device)
                    bound = PreparedDraftDistribution(
                        dummy_logits, state, slots, gens, live, prefix,
                        seed=seed, offset=offset, sampled=got_sampled,
                    )
                    if not write_dense:
                        bound.proposal.bind_support(
                            torch.empty((batch, DRAFT_CANDIDATES), dtype=torch.int64, device=device),
                            torch.empty((batch, DRAFT_CANDIDATES), dtype=torch.float32, device=device),
                            write_dense=False,
                        )
                    bound.bind_logits(src_bf16, bias)
                    bound.prepare()
                    bound.functional(dynamic_inputs=True)

                    # Verify dead buffers pruned from layout and zero logits/scores bindings in launched kernels.
                    self.assertNotIn("scores", bound.layout)
                    self.assertNotIn("top_p_workspace", bound.layout)
                    self.assertNotIn("shortlist_candidates", bound.layout)
                    for kernel in (*bound._candidate_kernels, *bound.proposal._kernels):
                        bound_names = {name for _, name in kernel.scratch_slots}
                        self.assertNotIn("logits", bound_names)
                        self.assertNotIn("scores", bound_names)

                    dense_logits = (src_bf16.float() + bias if bias is not None else src_bf16.float()).unsqueeze(1).contiguous()
                    ref_scratch = {k: torch.empty(s, dtype=dt, device=device) for k, (s, dt) in ref.layout.items()}
                    got_scratch = {k: torch.empty(s, dtype=dt, device=device) for k, (s, dt) in bound.layout.items()}
                    if not write_dense:
                        ref_scratch["support_ids"] = torch.empty((batch, DRAFT_CANDIDATES), dtype=torch.int64, device=device)
                        ref_scratch["support_probabilities"] = torch.empty((batch, DRAFT_CANDIDATES), dtype=torch.float32, device=device)
                        got_scratch["support_ids"] = torch.empty((batch, DRAFT_CANDIDATES), dtype=torch.int64, device=device)
                        got_scratch["support_probabilities"] = torch.empty((batch, DRAFT_CANDIDATES), dtype=torch.float32, device=device)

                    ref_probs = ref.run(
                        ref_scratch, dense_logits, candidates=prefix, seed=seed, offset=offset,
                        sampled=ref_sampled, slots=slots, generations=gens, live_rows=live,
                    )
                    got_probs = bound.run(
                        got_scratch, None, source_logits=src_bf16, source_bias=bias,
                        candidates=prefix, seed=seed, offset=offset,
                        sampled=got_sampled, slots=slots, generations=gens, live_rows=live,
                    )
                    torch.cuda.synchronize(device)

                    self.assertTrue(torch.equal(got_sampled, ref_sampled))
                    self.assertTrue(torch.equal(got_scratch["valid"], ref_scratch["valid"]))
                    if write_dense:
                        self.assertTrue(torch.equal(got_probs, ref_probs))
                    else:
                        self.assertTrue(torch.equal(got_scratch["support_ids"], ref_scratch["support_ids"]))
                        self.assertTrue(torch.equal(got_scratch["support_probabilities"], ref_scratch["support_probabilities"]))
                        # Also exercise run()'s internal support scratch allocation from source_logits when logits=None.
                        auto_scratch = {k: torch.empty(s, dtype=dt, device=device) for k, (s, dt) in bound.layout.items()}
                        auto_sampled = torch.zeros(batch, dtype=torch.int64, device=device)
                        bound.run(
                            auto_scratch, None, source_logits=src_bf16, source_bias=bias,
                            candidates=prefix, seed=seed, offset=offset,
                            sampled=auto_sampled, slots=slots, generations=gens, live_rows=live,
                        )
                        torch.cuda.synchronize(device)
                        self.assertTrue(torch.equal(auto_sampled, ref_sampled))
                        self.assertTrue(torch.equal(auto_scratch["valid"], ref_scratch["valid"]))


if __name__ == "__main__":
    unittest.main()

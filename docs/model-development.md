# Recipe and component development

This guide covers `hyperflare-recipes`-specific contracts: `RecipeParameters`,
reusable components in `hyperflare_recipes/components/`, recipe frontend assets,
and qualification harnesses. Shared engine contracts live in
`NVIDIA/hyperflare-inference`:

- [Core model development](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/model-development.md):
  canonical Transformers semantics, weight precision, projection fusion,
  prompt-renderer invariants, and width-one speculative decode.
- [Core preparation development](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/preparation-development.md):
  b12x tuning batches, persistent `CoreStorage` arenas, compiler-owned serving
  temporaries, TP compilation, runtime patches, and native core export.
- [GPU performance work](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/performance-work.md):
  measurement discipline, comparative `flare run` baselines, and cross-model
  scratch planning.
- [Direct execution](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/direct-execution.md):
  diagnostic `ignition debug-serve --direct [--eager]` fault isolation.

## Recipe declarations and `RecipeParameters`

Each recipe package under `hyperflare_recipes/recipes/` defines `RECIPE` (and
optional sibling recipes such as `MINI_RECIPE` or `QWEN4_35B_RECIPE`), a
`Recipe` from
[`ignition/declaration.py`](https://github.com/NVIDIA/hyperflare-inference/blob/main/ignition/declaration.py),
registered in [`hyperflare_recipes/recipes/__init__.py`](../hyperflare_recipes/recipes/__init__.py).
Keep `recipe.py` free of PyTorch and GPU imports so `ignition export MODEL --help`
and offline CLI planning run without loading CUDA dependencies.

Every recipe attaches a frozen `RecipeParameters` instance (`ignition.parameters`)
to `Recipe.parameters`. That instance is the single source of truth for CLI
flags, `MODEL --help`, defaults, bounds/choices, cross-field validation,
planning/memory adjustments, startup summaries, `Plan.to_dict()`,
`reproduction_args`, and `PreparationManifest` entries:

- Attach core Helios-ABI capability groups (`SpeculationParameters`,
  `VisionParameters`, `PromptLogprobsParameters`, `MixedPrefillParameters`) from
  `ignition.parameters` when supported, or leave them `None`.
- Compose reusable recipe-domain groups from
  [`hyperflare_recipes/parameters.py`](../hyperflare_recipes/parameters.py):
  - `NativeDenseActivationsParameters` (`--native-dense-activations`)
  - `PackedPrefillParameters` (`--packed-prefill` / `--no-packed-prefill`,
    default off, shared `W_req = 128` text-only `TERMINAL_PREFILL` catalog)
  - `StreamOverlapParameters` (`--no-stream-overlap`)
  - `ContextParallelParameters` (`--no-context-parallel`) and
    `HybridContextParallelParameters` (`--dcp-size`)
  - `ExpertScaleCompressionParameters` (`--expert-scale-compression native|csf`)
  - `OnlineMXFP8Parameters` (`--online-mxfp8`, `--online-mxfp8-scope`)
  - `DraftQuantizationParameters` (`--draft-head-quantization`,
    `--draft-body-quantization`, `--markov-head-quantization`)
  - `TieredMoeOffloadParameters` (`--enable-offload`, `--offload-only`,
    `--offload-predictor auto|learned|direct|none`,
    `--offload-predictor-weights`, `--offload-extents-dir`): on SM120/SM121
    packed FP4 MoE recipes, `--enable-offload` exports one unified core with
    fixed-residency and 3-tier offload deployments sharing 4 KiB-aligned
    routed-expert slabs (add `--offload-only` to omit the resident deployment,
    which clamps omitted concurrency/speculation defaults to leaner offload
    bounds).
- Put single-recipe options on a recipe-local `RecipeParameters` subclass via
  `param(...)`, overriding hooks (`validate`, `filter_world_sizes`,
  `adjust_weights_bytes`, `adjust_rank_costs`, `manifest_parameters`,
  `reproduction_args`) only where needed.
- Subclass `BasePreparationConfig` (`ignition.preparation.bootstrap`) and embed
  `plan.parameters` via `common_preparation_kwargs`. `PreparationManifest`
  serializes exclusively from resolved `RecipeParameters` and checkpoint
  provenance.

## Reusable model components

Keep model-specific composition, checkpoint mapping, state layouts, and graph
catalogs in `hyperflare_recipes/recipes/`, and place reusable b12x/Triton/CUDA
building blocks in `hyperflare_recipes/components/` so recipes can compose them
independently without a shared model framework:

- **Projections, MoE, and offload:** `linear.py` (`UnquantizedProjection` for
  BF16 weights with FP32 accumulation/output; `QuantizedProjection`),
  `moe.py`, `moe_sm103.py`, `sm103_nvfp4_csf_moe.py`, `megamoe*.py` (SM103
  MegaMoE using the external `local-inference-lab/DeepGEMM` fork at preparation
  time), `tiered_moe*` / `tiered_moe_offload.py`, and `sm103_expert_mover.py`.
- **Overlap, fusion, and TP collectives:**
  - `expert_overlap.py` (`ConcurrentSharedExpert`) and `projection_overlap.py`
    (`ConcurrentProjectionChain`) manage auxiliary-stream forks and joins with
    explicit pending records exposed to Inductor. `ConcurrentSharedExpert(...,
    defer_launch=True)` records routed kernels before shared kernels; measure
    both orderings in the complete model graph (DeepSeek V4.1 records shared
    first at 1–4 rows and routed first at larger capacities, but crossovers are
    geometry-dependent).
  - `mhc.py` (`PreparedMHC`) supports fused post/pre hyperconnection mixing;
    `vocabulary.py` (`PreparedVocabularyProjection`) shards contiguous
    vocabulary partitions across TP ranks before designated-rank sampling.
  - On Qwen3.8 Flash, QSA index projection/selection overlaps QKV projection,
    normalization, RoPE, and KV writes on single-host PCIe paths (through 16
    rows unsharded, and for group-split sharded QSA decode capacities), while
    multi-host RoCE TP2 and TP4 runs execute group-split sharded QSA serially on
    the single captured stream.
- **Dense MXFP8 activation quantization:** `fused_act_mxfp8.py` is an optional
  adapter for b12x's private SM120 `FusedActMxfp8Kernel` (module
  `b12x.quantization.mxfp8._fused_act_mxfp8`). It feature-detects the module and
  the callable signatures of its compile, launch and support helpers; the base
  signature exposes plain `silu_and_mul` and clamped `swigluoai`, while the
  extended signature also exposes `round_silu`, `clamp_after_silu`,
  `sigmoid_div_rn`, device-side `live_tokens` and independent
  `incoming_pdl`/`release_dependents` flags. The adapter maps a finite SwiGLU
  clamp to `swigluoai` with the recipe's `swiglu_alpha` and `swiglu_beta`
  (DeepSeek V4.1 uses `limit=10`, `alpha=1`, `beta=0`) and unclamped ordinary
  SwiGLU to `silu_and_mul`, forwards extended keywords only when the installed
  signatures expose them, defaults to fast-math sigmoid and swizzled 128x4
  scale layout matching `mxfp8.dense_rows_storage_shapes`, and reports
  unsupported configurations (extended semantics on the base kernel, live-token
  gating without `live_tokens`, or an unclamped affine activation) so callers
  keep the staged `hyperconnection.run_swiglu` plus MXFP8 row-quantization path.
  The kernel requires SM120/SM121 and does not export activation output;
  compiled bundles must be materialized before CUDA graph capture.
  `compile_fused_act_bundle` rejects `emit_act=True`, validates base and extended
  specialization fields, rejects `use_pdl=True` combined with `incoming_pdl` or
  `release_dependents`, and `launch_fused_act_mxfp8` checks the compiled bundle's
  scale-row, `max_m`, intermediate width, activation, layouts, fast-math/PDL and
  extended flags, and device ordinal against the launch arguments (`max_m=None`
  resolves from the bundle). `launch_swiglu_mxfp8` returns `False` when the
  recipe activation semantics cannot map onto the installed kernel signature;
  callers that need a capability, device, or shape fallback preflight through
  `resolve_fused_act_swiglu` or `supports_swiglu_fused_act` first.
  `public_swiglu_route_available()` detects the transparent b12x SwiGLU rows
  route (`b12x._lib.quant.mxfp8_rows` route helpers), which owns exact
  `sigmoid_div_rn`, live-token gating and independent PDL parity for every
  eligible shape. `fused_act_pdl_enabled` resolves b12x's
  `sm120_decode_pdl_default` policy and preserves `use_pdl=True` only when that
  helper is absent; `fused_act_pdl_compile_launch_kwargs` maps the resolved
  policy to the base `use_pdl` flag or, on the independent-PDL signature, to
  `use_pdl=False` with `incoming_pdl=<policy>` and `release_dependents=False`
  so compile and launch agree. `dense_epilogues.PreparedFusedSwiGLUDown` defers to that
  public route when present and otherwise declares a companion
  `flare.fused_act_mxfp8` plan when the down weight's `padded_in_features`
  equals the gate/up intermediate width (64-aligned, at most 32768) and the
  device and b12x module support the requested kernel options. The companion
  compiles in that plan's compile job and at execution launches the fused
  activation+MXFP8 quantizer into the same dense-row value and scale bases
  before running the dense GEMM with the old `swiglu_quant`/`swiglu_quant_live`
  runners replaced by no-ops. It is weakly keyed by the dense plan, so it
  remains live while that plan is reachable after component finalization.
  Execution rejects companion query-geometry or activation mismatches, missing
  `scale_rows`, and dense workspace 6D MMA-scale layouts that differ from the
  adapter's, failing before launch rather than dispatching a stale
  specialization. Unsupported shapes, activation semantics, live-token gating
  without extended support, or devices keep the staged blockscaled plan and its
  quantizer unchanged.
- **Batching, speculation, and steering:** `paged_batch.py` (`PreparedBatch`,
  `RotaryBatch`), `packed_prefill.py` (shared `W_req = 128` packed
  `TERMINAL_PREFILL` catalog and schema guards), `mixed_batch.py`
  (`PreparedMixedBatch`, `PreparedMixedGeneration`, enforcing `cu[prefill_row]`
  indexing and cross-role duplicate-slot rejection), and `dspark.py`
  (`PreparedFeedbackCapture`, `PreparedContext`) support additive packed
  multi-request text-only prefill (`B >= 2`, see
  [`packed-prefill-design.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/packed-prefill-design.md))
  and shared `MIXED` prompt/decode batching. `steering.py` implements
  per-request subspace steering sidecars driven by
  `core_parameters.steering_scale` in `[0, 1]`.
- **Mixed rank catalogs during TP tuning:** When ranks hold unequal local
  catalogs on identical devices with matching scratch limits,
  `RecordedPreparationSession._mixed_tuning_batches` exchanges dependency-closed
  component keys and fingerprints via `CollectivePreparation.gather_tuning_metadata`,
  sharding identical local components first and running remaining rank-private
  or collective requests afterward while non-owning ranks still join completion
  and failure relays.
- **Temporary lifetimes:** Prefer invocation-local tensors allocated in compiled
  forwards over caller-owned scratch pools. Step, Muse, and MiMo retain
  caller-owned graph-buffer pools whose cursors must reuse storage only after
  the last consumer while keeping concurrent branches and draft context
  disjoint. Preserve model-specific retention boundaries (Qwen image validation
  before active metadata and prefill target residuals through feedback
  absorption; recurrent correction/compressor records through accepted-state
  commit; DeepSeek bounded decoder suffix disjoint from full prefill).

## Sampling and frontend assets

Follow
[sampling and frontend metadata](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/model-development.md#sampling-and-frontend-metadata)
and
[prompt renderers and checkpoint boundaries](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/model-development.md#prompt-renderers-and-checkpoint-boundaries)
in `NVIDIA/hyperflare-inference`: verify `Recipe.sampling_defaults` manually
against each model card (citing the source at the declaration; never infer from
`generation_config.json` or another model) and declare `SamplingDefaults.ranges`
only from author recommendations.

Recipe frontend asset conventions in this repository:

- **Insertion patches (`assets/*.patch.json`):** Bundled patch files store only
  message-mark offsets, pinned HF source location, and exact source/result
  SHA-256 digests—never upstream template text.
- **Step-5 (`hyperflare_recipes/recipes/step5/frontend.py`):** Replaces
  `generation`/`endgeneration` training-span tags before applying its patch.
- **Kimi K3 and K3.1:** Bundle segmented XTML templates as project code in
  `hyperflare_recipes/recipes/{kimi3,kimi31}/assets/chat_template.jinja`.
- **DeepSeek V4 and V4.1:** Use programmatic Rust encoders (`deepseek-recipe` in
  Helios) with no template asset.
- **Gemma 4:** Fetches Google's canonical templates via the hub cache for every
  publisher/quantization, selected by hidden size:
  `chat_template.google-e2b-e4b.patch.json` (`google/gemma-4-E4B-it@ee0ef602`)
  for 1536/2560 (E2B/E4B) and `chat_template.google.patch.json`
  (`google/gemma-4-26B-A4B-it@4d7ae498`) for 2816/3840/5376 (12B/26B-A4B/31B,
  appending an empty thought channel when thinking is disabled).
- **GLM-5.3 calibrated checkpoint (`glm-5.3-flash-nvfp4`):** Fetches the
  canonical template from `zai-org/GLM-5.3-Flash@46a050be` rather than using the
  checkpoint's bundled copy (which writes literal `None` for null-content
  tool-only messages).

To run recipe template-patch tests, populate `FLARE_TEST_TEMPLATE_DIR` using
`tests/frontend/prepare_templates.py` from `NVIDIA/hyperflare-inference` (fetches
pinned templates only, no weights):

```sh
python /path/to/flare/tests/frontend/prepare_templates.py --output /tmp/flare-test-templates
FLARE_TEST_TEMPLATE_DIR=/tmp/flare-test-templates \
  .venv/bin/python -m pytest tests/preparation/test_template_patches.py tests/recipes/test_frontend_fixtures.py -q
```

## Qualification and performance harnesses

Comparative serving benchmarks against other runtimes must use exported cores
through `flare run` (never `ignition debug-serve`). Within this repository, use:

- **`ignition bench MODEL`:** Supported on `qwen3.8-27b`, `kimi-k3.1-pro`, and
  `nemotron-bolt-24gb` (`benchmark_world_sizes` on `Recipe`); times complete
  speculative rounds or `--prefill --prefill-chunk-size N` chunks with CUDA
  events without export or HTTP ([benchmark CLI](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#gpu-graph-latency-benchmark)).
- **`qualify/gpu_replay.py` and `qualify/replay_floor.py`:** Measure complete
  multi-rank GPU graph duration (including vocabulary projection, collectives,
  and sampling) and replay floor. `--check-compiled` compares logits, completion
  records, and final request/hybrid/KV state over 256 steps against uncompiled
  graphs (requires deterministic kernels; nondeterministic reductions use
  repeatability bounds).
- **Component & subsystem benchmarks:**
  - `scripts/benchmark_csf_conversion.py --snapshot PATH [--tp-size N --tp-rank R]`
    measures CSF scale reads, GPU regrouping, native preparation, and upload.
  - `scripts/benchmark_qwen38_moe.py`, `scripts/benchmark_inkling2_mini_experts.py`,
    `scripts/benchmark_minimax_graph.py`, and `scripts/benchmark_server.py`.
- **Qualification & parity drivers:** `qualify/host_cache.py`,
  `qualify/host_cache_isolation.py`, `qualify/inkling2_mini_{reference,vision_reference,logits}.py`,
  `qualify/muse_spark_{logits,reference_layers}.py`, `tools/kimi31_draft_probe.py`,
  `tests/components/test_ple_delivery_cuda.py`, and `tests/recipes/test_qwen38_ple.py`.

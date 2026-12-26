# DeepSeek V4 and V4.1 recipes

Both recipes use native programmatic Rust prompt encoders (`deepseek-recipe` in
Helios, tokenizer asset only, atomic `<｜deepseek_image｜>` token ID `129264`),
defaulting to thinking enabled with `high` effort (`low`, `high`, `xhigh`,
`max`; rejecting `drop_thinking`, assistant continuation, and
`add_generation_prompt=false`). DeepSeek V4.1 also accepts integer scores
`1..=100` in `reasoning_effort` (prompt hint, not a token budget).

## `deepseek41` (`deepseek-v4.1-flash`)

- **Checkpoint and topology:** `deepseek-ai/DeepSeek-V4.1-Flash-1017` (475.2 GiB
  stored / 285.5 GiB device, 1,048,576-token context, 128-token logical pages,
  `SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1)`). Supports TP3, TP4,
  TP6 (plus TP1 and TP2 with `--enable-offload`, and explicit SM103 TP1). When a
  snapshot-local TrellisMX sidecar (`trellismx_tp{W}/` or canonical
  `trellismx_tp2/` resharded on the fly for `W` in `{1, 2, 3, 4, 6}`) is present,
  resident TP2 is also supported without `--enable-offload`, and unified multi-TP
  exports share canonical TrellisMX atoms across resident and offloaded topologies.
  TP3 splits 2,304-wide experts cleanly into 768-wide shards, pads 8 attention
  output groups to 9 (zero query/output weights on rank 2's extra group), and
  shards vocabulary into 43,136-row slices (excluding 128 padded logits before
  sampling).
- **Engram tables:** 188.8 GiB stored once in the core in checkpoint row order
  (each host holds the full table; local ranks share reader/cache; TP4 assigns
  2 bigram, 2 trigram, and 2 four-gram heads round-robin per rank; TP3 divides
  24 heads evenly). Disk delivery defaults on; `--embedding-table-resident-scales`
  defaults on discrete GPUs and off on unified memory (additive to row cache);
  `--embedding-table-storage ram` loads full tables into host RAM. Engram
  n-grams do not cross image boundaries.
- **Precision, scales, and MLA:** Target vocabulary head stays BF16 weights with
  FP32 logits. `--expert-scale-compression` defaults to `csf` (shared expansion
  scratch, ~3% conservative weight reduction estimate; pass `native` to keep
  uncompressed scales). `--mla-compute-mode` defaults to `bf16` (`auto` lets
  b12x select arithmetic while preserving packed KV). Under `--dp-ep`,
  `--dp-ep-verify-w4a4-mx` (with optional `--dp-ep-verify-w4a4-mx-p1-only` for
  hybrid W4A4 Phase 1 + W4A8 Phase 2 and `--dp-ep-verify-w4a4-mx-min-tokens`,
  default `128`) opts wide packed-verify routed MoE graphs into SM120
  `W4A4_MX` activations, and `--draft-w4a4-mx` (requires `--prefill-w4a4-mx`,
  `--dp-ep`, and DSpark) opts wide draft-body graphs (`>= 128` tokens) into
  `W4A4_MX`; both default off so decode, narrow graphs, and default exports
  retain existing `W4A8_MX` compile keys.
- **Speculation (`dspark` / `dfly2`):** Defaults to DSpark (7 drafts, 128-row
  packed target cap, 64-graph budget; `--speculative-method dfly2` selects
  DFLY2, max 5 drafts, required for `--draft-body-quantization`). Independent
  draft head overrides: `--draft-head-quantization nvfp4|mxfp8` (retains target
  BF16 head; extra quantized copy not in initial weight estimate) and
  `--markov-head-quantization nvfp4|fp8` (row-scaled E4M3 with FP32 scales).
  Re-export fresh weights when first changing head quantization.
  `PreparedContext` main and context-KV projections enable device live-row
  gating starting at `32` tokens (clamping `benchmark_live_tokens` to
  `min(tokens, max(128, (tokens * 2) // 3))`), and `PreparedDraft` vocabulary
  heads enable live-row gating above `8` head rows with the same capacity
  clamp.
- **CP4 terminal prefill and half-B shared overlap (`--dp-ep-cp-prefill`):** At
  world size `4`, `--dp-ep-cp-prefill` emits chunk-bounded
  `cp4_terminal_prefill{2048,4096}[-no-mtp]` (`terminal_prefill`) graphs that
  run the CP4 zig-zag encoder, gather the bounded `128`-token suffix state
  (`51 * 128 = 6,528` transport rows of `512` BF16 columns) over the existing
  CP4 `DcpAllToAll` KV gather channel (`0` extra collective IPC slab bytes when
  `cp4_prefill16384` sizes the channel to `10,240` rows), and execute the
  bounded decoder suffix + sampling in lockstep across all four ranks. Inside
  dual-channel CP prefill layers, the half-B shared MLP runs after half-B EP
  dispatch starts and before half-A dispatch wait to overlap main-stream MLP
  compute with both in-flight PCIe dispatches.
- **Recipe-specific options (`DeepSeek41Parameters`):**
  - `--packed-prefill`: prepares up to four text-only `TerminalPrefill` shapes
    (`W_req <= 128`, `P <= 2,048`, executing all 40 layers without bounded
    decoder-suffix truncation; see
    [`packed-prefill-design.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/packed-prefill-design.md)).
  - `--vocabulary-parallel-sampling`: keeps proposal/verification probabilities
    on vocabulary-owning ranks (admits TP2, TP4, and TP6, plus TP3 on
    cross-host SM121 RoCE or when PCIe `DcpAllToAll` supports TP3; also admits
    TP1 with `--enable-offload` for non-DFly2 unified exports, where TP1
    executes single-GPU full-vocabulary sampling while retaining the
    vocabulary-parallel `markov_head` LCM partition layout). Requires positive
    draft depth, BF16 or FP8 Markov weights (rejects NVFP4 Markov), and
    disabled top-k/top-p/min-p. Changes Markov partition layout (needs fresh
    weight export). Qualified at TP4 concurrency 1; TP2 and higher concurrency
    remain open in [docs/TODO.txt](../TODO.txt).
  - `--prefill-dma-codec {bf16,mxfp8,mxfp8-ag,mxfp8-a2a,mxfp8-2x2,mxfp4-a2a}`
    and `--dp-ep-narrow-dma-mxfp8`: opt-in compressed prefill PCIe DMA wire
    codecs. `--prefill-dma-codec` defaults to explicit lossless `bf16` (empty
    b12x `fp8` mode overriding ambient `B12X_PCIE_DMA_FP8`); `mxfp8` selects
    `mx_ring`, `mxfp8-ag` selects `mx`, `mxfp8-a2a` selects `mx_a2a`,
    `mxfp8-2x2` selects `mx_2x2` (4-rank half-exchange), and `mxfp4-a2a`
    selects `mx4_a2a` (4-rank block-32 MXFP4), failing closed when the
    installed `b12x.comm.pcie.DmaAllReduce` lacks support for the requested
    mode. `--dp-ep-narrow-dma-mxfp8` (mutually exclusive with compressed
    `--prefill-dma-codec`, requires narrow DP-EP graphs, stream overlap, and
    `prefill_chunk >= 1,024`) runs custom block-32 MXFP8 exchange/owner-sum/
    gather (`5,280` vs `10,240` bytes/row) on pipelined narrow prefill DMA
    phases. In DP-EP collectives, `--ep-combine-codec` and
    `--prefill-ep-combine-codec` also accept `mxfp4` (fail-closed against b12x
    `SUPPORTED_COMBINE_CODECS`, `hidden/2 + align16(hidden/32)` bytes/row), and
    isolated two-strip verify/decode TBO waves reuse prefill codec aliases
    (auto-enabling `w4a4_mx_activations` on `uint8` MXFP4 prequantized inputs).
  - `--row-shard-prefill` / `--row-shard-attention`: row-sharded prefill (and
    sequence-parallel attention when both are set; `--row-shard-attention`
    requires `--row-shard-prefill`). Admits TP2 and TP4 on SM120/SM121, plus TP3
    when cross-host SM121 RoCE or PCIe `DcpAllToAll` TP3 support is available.
    Rejected on standalone `--enable-offload` runs; permitted on unified
    `--enable-offload` exports where offloaded entries strip `--row-shard-prefill`
    and `--row-shard-attention` while resident entries retain them. Qualified for
    text serving at TP4 on single-host SM120 PCIe; SM103, SM121, TP2, TP3, TP6,
    RoCE, vision, and scored prefill remain open in [docs/TODO.txt](../TODO.txt).
  - `--enable-offload`: unified fixed-residency + 3-tier MoE offload export on
    SM120/SM121 (enables TP1 and TP2 on standard checkpoints, and rate-grouped
    TrellisMX P8 offload / canonical multi-TP LCM sharing when a snapshot-local
    TrellisMX sidecar is present).
  - `--steering-sidecar PATH`: removes a layer direction from attention and
    shared-expert outputs scaled by `core_parameters.steering_scale` in `[0, 1]`
    (unsupported on reference SM103 preparation).
  - `--dp-ep` (with `--max-concurrency-per-rank N`, `--ep-dispatch-codec
    mxfp8|bf16`, `--ep-combine-codec bf16|mxfp8`, `--ep-expert-layout
    interleaved|contiguous`, and `--ep-hetero-recv-tokens N`): switches
    DeepSeek V4.1 from tensor parallelism to Data-Parallel Attention plus
    Expert-Parallel MoE on 2, 4, or 8 single-host SM120 PCIe GPUs. Each rank
    replicates 64-head MLA attention, KV/DSA caches, 24-head Engram lookup
    (coalesced into one zero-copy segment per plane), shared MLP, and the full
    vocabulary head while sharding the 384 target and 128 DSpark draft routed
    experts over `b12x.comm.pcie.EpAllToAll`. Because each DP rank holds its own
    independent request slots and KV pool (total fleet slots = `N * world_size`),
    `--dp-ep` rejects bare `--max-concurrency` (and `[defaults]` / `[models.*]`
    `max_concurrency` unless overridden via `--max-concurrency-per-rank N`),
    defaults to `32` slots per rank when neither is configured, and emits
    `--max-concurrency-per-rank` in `reproduction_args` while keeping the single
    canonical per-rank `max_concurrency` deployment parameter in
    `PreparationManifest`. `--max-concurrency-per-rank`, `--ep-dispatch-codec`,
    `--ep-combine-codec`, `--prefill-ep-dispatch-codec`,
    `--prefill-ep-combine-codec`, `--ep-expert-layout`,
    `--ep-hetero-recv-tokens`, `--dp-ep-prefill-tbo`, `--dp-ep-verify-tbo`,
    `--dp-ep-verify-tbo-min-tokens`, and `--dp-ep-tbo-reserve-sms`
    all require `--dp-ep`. By default, `PreparedEpAllToAll` dispatches on the
    auxiliary stream concurrently with the non-cooperative shared MLP; SM120
    auxiliary-stream SM co-residency profiling remains open (see
    [docs/TODO.txt](../TODO.txt)), so pass `--no-stream-overlap` to serialize
    dispatch onto the main stream if contention appears.
    `--ep-hetero-recv-tokens N` sets the minimum cross-rank total EP MoE receive
    token capacity per rank graph for heterogeneous waves (summed across all
    ranks, at most `world_size * 4,096`; `0` disables the floor). Defaults
    preserve checkpoint precision (`mxfp8` dispatch matching `W4A8_MX` MoE
    activations, lossless `bf16` combine, `interleaved` expert layout, and `0`
    heterogeneous receive floor) and record derived `ep_max_local_tokens`
    (capped at `4,096` by default) in signed `PreparationManifest` deployment
    parameters. Opt-in `--prefill-ep-dispatch-codec` (`auto`, `mxfp8`, `mxfp4`,
    `bf16`; `mxfp4` requires `--prefill-w4a4-mx`) and
    `--prefill-ep-combine-codec` (`auto`, `bf16`, `mxfp8`) alias prefill-only
    wire codecs onto the base EP IPC slab (`0` extra IPC slab VRAM) for
    collective-class-isolated `EncoderOnly` prefill layers and two-strip
    `FullMainOnly` prefill layers while preserving lossless base codecs on
    decode, split-verify, and single-strip `FullMainOnly` waves. Opt-in
    `--dp-ep-prefill-tbo` enables two-strip dual-channel pipelined DP-EP overlap
    on even prefill graphs with `T >= 1,024`, and opt-in `--dp-ep-verify-tbo`
    enables two-strip dual-channel pipelined DP-EP overlap on decode and
    packed-verify (`mode in ("decode", "verify")`) graphs with `T >= 627` by
    default (`--dp-ep-verify-tbo-min-tokens` lowers the floor across `78..627`,
    for example `192` for two `96`-token strips or `78` for two `39`-token
    strips; odd tails are padded, draft and narrow graphs are unchanged, and
    `--no-stream-overlap` disables the split). Under `--dp-ep-prefill-tbo` with
    stream overlap at `4,096`-token prefill chunks, the two independent EP
    channels split the `4,096`-token slab into two `2,048`-token channels; with
    verify TBO off, the second channel uses prefill codec widths directly
    (saving `60 MiB` per rank at DP4 under MXFP4 dispatch), while enabling
    verify TBO keeps the second channel at base widths. Dual-channel TBO issues
    strip-1 routing and channel-1 dispatch before strip-0 shared MLP so both
    dispatches overlap strip-0 shared MLP and strip-0 routed MoE, overlaps
    strip-0 combine with strip-1 routed MoE using `--dp-ep-tbo-reserve-sms`
    (`0..32`, default `8`) reserved SMs on `PreparedRoutedExperts`, clamps
    manifest `ep_max_local_tokens` strictly below the active two-strip threshold
    only when stream overlap and an eligible two-strip catalog are active
    (declaring `ep_tbo_hetero_recv_tokens` / `ep_prefill_tbo_min_tokens` only
    for active even prefill TBO and preserving single-strip slab/floor sizing on
    sub-threshold or odd prefill catalogs), caps single-strip heterogeneous
    receive envelopes to `world_size * max(ep_max_local_tokens,
    ep_coexec_prefill_max_tokens)` when `--ep-hetero-recv-tokens` exceeds that
    peer bound, and sizes two-strip receive buffers to
    `min(ep_hetero_recv_tokens, world_size * strip_runtime_cap)`.
    Adding `--dp-ep-narrow-max-fleet-concurrency K` (`0` = off, recommended
    `32`, bounded by `min(64, per-rank concurrency)`, requires `--dp-ep` and
    positive learned draft depth) embeds compact `narrow-*` graphs executing
    tensor-parallel attention and rank-local EP MoE in lockstep across all
    ranks for up to `K` simultaneous fleet-wide requests; fleet demand above
    `K` runs on wide DP-EP graphs up to `world_size * per-rank concurrency`.
    Planning budgets derive narrow weight-repack bytes and PCIe collective IPC
    slab bytes from checkpoint geometry (`dp_ep_narrow_weights_bytes()` and
    `dp_ep_narrow_collective_bytes()` in
    `hyperflare_recipes/recipes/deepseek41/config.py`) rather than fixed
    literals: at world size `4` with 3-layer DSpark speculation, the budgeted
    repack upper bound (full checkpoint precision across target and draft
    `wo_a`/`wo_b`, shared MLP, and the two Engram projections) is `1,301.8 MiB`
    per rank with an unquantized draft head, `1,390.6 MiB` per rank with
    `--draft-head-quantization nvfp4`, and `1,469.5 MiB` per rank with
    `--draft-head-quantization mxfp8` (`2,575.1` / `2,752.6` / `2,910.5 MiB` at
    world size `2`; `823.7` / `868.2` / `907.8 MiB` at world size `8`, which
    includes a 64-aligned zero-padded BF16 target-head copy of `165,806,080`
    bytes and omits `narrow_markov_head` because narrow vocabulary-parallel
    sampling is disabled at world size `8`). With `K = 32`, `prefill_chunk =
    4096`, and speculative token capacity `128` (`256`), the budgeted narrow
    PCIe collective IPC slabs add `224.9 MiB` (`274.3 MiB`) per rank at world
    size `4` without `--packed-prefill`, or `263.5 MiB` (`310.4 MiB`) with
    `--packed-prefill`; `prepare_rank()` records the realized peer-storage
    delta in `memory_report["narrow_collective_slab_bytes"]` and graph count in
    `memory_report["narrow_graphs"]`. Wide and `narrow-*` graphs share
    `core_storage.graph_pool`, whose incremental CUDA graph-pool footprint is
    not separately budgeted before capture. Recorded verbatim as
    `dp_ep_narrow_max_fleet_concurrency` in signed `PreparationManifest`
    deployment parameters when positive and omitted when `0`. Cores carrying
    `narrow-*` graphs require companion Helios dual-catalog contract support
    because pinned Helios (`c55234cd`) indexes serving graphs in a single flat
    namespace and treats equal-shape wide and `narrow-*` graphs as duplicates;
    when the flag is `0`, no `narrow-*` graphs or manifest key are emitted.
    `--ep-hetero-recv-tokens` is bounded by `world_size * 4,096` during
    validation so the signed manifest matches the runtime receive capacity.
    Rejects `--enable-offload`, `--offload-extents-dir`, TrellisMX sidecar
    checkpoints, `--row-shard-prefill`, `--row-shard-attention`,
    `--vocabulary-parallel-sampling`, `--speculative-method dfly2`, SM103, and
    multi-host or RoCE placements (`--ranks > 1`, `--roce-ring`, `--roce-chain`).
    Requires `b12x.comm.pcie.EpAllToAll` in FlashInfer, Ignition view
    realization at `flare::storage_call` boundaries, and companion Helios DP-EP
    native serving support. The Layer 2 multi-GPU replay and parity driver lives
    at `qualify/deepseek41_dp_ep.py` (`python -m qualify.deepseek41_dp_ep --gpus
    0,1,2,3 --dp-ep --max-concurrency-per-rank 64 --max-hidden-rel-l2 <bound>
    --min-hidden-cosine <bound> --output /tmp/deepseek41-dp-ep.json`, supporting
    `--mode all|ep-ops|model` and `--record-only` for initial un-gated trace
    capture, which records `"passed": null`);
    locked-environment export, execution of that SM120 replay/parity run,
    auxiliary-stream SM co-residency profiling, and
    2-GPU/8-GPU/alternate-codec/layout qualification remain open in
    [docs/TODO.txt](../TODO.txt).
  - **Split speculation and packed grammar masks (`--speculative-schedule`,
    `--split-speculative-drafts`, `--packed-grammar-mask`):** `--speculative-schedule {fused,split,both}`
    (default `fused`, requires positive learned draft depth, rejected on
    single-GPU reference SM103) splits adaptive packed speculative rounds into
    paired `packed-proposal{B}x{W}-drafts{D}` (`packed_token_capacity = B`,
    `confidence_width = D`) and
    `packed-verify{B}x{W}-drafts{D}-tokens{P}` (`confidence_width = 0`) graphs
    (plus matching `narrow-` graphs when `--dp-ep-narrow-max-fleet-concurrency`
    is positive). `--split-speculative-drafts N` (default `0`) preserves the
    configured depth at zero; positive values require `split` or `both`, set
    split `W=N+1` and `D=N`, omit split verifiers with `P > B*W`, and size split
    storage and grammar buffers to the selected geometry. Fused graphs under
    `both` retain the configured full depth. Wide and narrow catalogs each
    allocate their own zero-initialized
    `SplitProposalStorage` (declared in `export_zero_ranges` so the exporter
    omits disposable bridge tensors from the serialized core image and zeroes
    them at load; dominant term `max_split_batch * D * vocab_shard * 4` bytes
    for FP32 proposal probabilities). With `--speculative-schedule both`, full
    split depth, and `--packed-grammar-mask` disabled, split verification graphs
    reuse each fused twin's prepared target forward; shallow split graphs prepare
    their own targets. Enabling `--packed-grammar-mask` (default
    off, requires `--speculative-schedule` in `{split, both}`) allocates one
    shared host-mapped `packed_grammar_drafts` output buffer
    (`int32[max_split_batch, D]`, omitted from graph `inputs`) populated by split
    proposal graphs and one shared zero-initialized device `packed_grammar_mask`
    buffer (`int32[max_split_batch, W, ceil(vocab / 32)]`, declared in
    `export_zero_ranges`, emitted in `ExecutionManifest.graphs[].input_bindings`
    on split verification graphs only and intentionally omitted from
    `ModelContract.graphs[].inputs` like transport-level `frame_index`,
    `submission_sequence`, and `logprob_*` bindings so the Protobuf
    `InputSource` schema stays unchanged). Because `packed_grammar_mask` is
    zero-initialized on device, an unstaged mask scores every token `-inf` and
    invalidates every masked verification row (including rows with
    `grammar_enabled == 0`) until the runtime populates allowed token bits (or
    all-ones `-1` for unconstrained, padded, and zero-live rows) for every live
    submission row. When bound on a
    verification round, `packed_grammar_mask` applies unconditionally by
    submission row and verification position in both full-vocabulary and
    vocabulary-parallel target scoring, replacing the 2-D per-slot
    `sampling_grammar_mask` across all verification positions. Persistent
    `SplitProposalStorage` (including one-shot cohort replay stamps checked by
    `PreparedSplitVerifyRound` so mispaired, stale, or duplicate verify replays
    fail closed) and `packed_grammar_mask` device bytes are accounted
    for in `DeepSeek41Parameters.adjust_weights_bytes()` and reported as
    `split_proposal_storage_bytes` and `packed_grammar_mask_bytes` in
    `memory_report`. Both non-default
    values are emitted in `PreparationManifest` `COMBINE` parameters and omitted
    at defaults. Serving cores exported with split speculative graphs or packed
    grammar masks requires companion Helios split-speculative runtime support,
    and the paired speculative graph / packed-grammar serving contract requires
    project-owner approval prior to upstream merge. Exported `--packed-prefill`
    graphs follow the text-only `terminal_prefill` contract with
    `token_capacity = max_query_tokens` (`128`) and no vision metadata bindings.
  - **`--interleaved-kv-pages`:** Opt-in (default off) KV pool layout that packs
    all eight DeepSeek V4.1 compressed KV planes
    (`layer{2,8,14,20}.{latent_page,index_page}`) into a single 256 B-aligned
    `[pages, 113_920]` slab (`cache.kv_pages`, no internal padding because all
    eight plane widths are 256 B multiples) instead of
    eight separate GPU plane allocations. Preserves `continuation_layout`
    `row_bytes`, `page_bytes`, and Selene `codec_layout` field encodings
    (`LATENT_FP4` on all four latent planes and `BYTES` on all four index planes)
    while collapsing eight per-plane host/NVMe offload DMAs and four snapshot
    partial-page copy launches into one contiguous slab transfer (reducing the
    4 KiB-padded offload record from `135,168` B to `114,688` B, `-15.15%`).
    Emitted as a `COMBINE` parameter in `PreparationManifest` when enabled and
    omitted at default; rejected on single-GPU reference SM103 preparation.
- **Elastic CSF shadow capacity cache (`--ep-shadow-profile`):** Preparation
  caches per-layer CSF shadow record capacities under the resolved
  `shadow_experts` budget tuple, so layers with `K_l == 0` report `0` capacity
  and allocate no shadow CSF sub-arena while active layers keep aligned record
  capacity. `prepare()` registers inspected snapshot capacities and
  prepared-rank `memory_report` capacities under that same budget key, with
  list/tuple key normalization and profile-path budget fallback, and fails
  closed when ranks report partial or divergent capacity vectors. Signed
  `ep_shadow_csf_w13_record_capacity` and
  `ep_shadow_csf_w2_record_capacity` manifest lists are emitted from those
  records for uniform and elastic CSF shadow exports after preparation.
- **DGX Spark TP3 note:** On GB10, TP3 with concurrency 32, 4 image slots, 7
  DSpark drafts, BF16 MLA, and CSF scales uses ~104.7 GiB/rank before cache
  backing; serve with `--memory-limit=-1G` (a 4 GiB reserve leaves insufficient
  memory for continuation rows).
- **Elastic shadow experts and live CSF shadow sub-arenas (`--ep-shadow-experts`,
  `--ep-shadow-profile`, `--ep-shadow-layer-experts`):** Under `--dp-ep`,
  `--ep-shadow-experts K` replicates
  hot remote routed target experts into local slots (`0` = off, up to `64`
  uniform per layer matching Ember `MAX_EP_SHADOW_EXPERTS`, or up to `16` per
  layer when the profile supplies per-layer `shadow_experts: [K_0..K_39]`
  elastic budgets matching Ember `MAX_ELASTIC_EP_SHADOW_EXPERTS`).
  `--ep-shadow-layer-experts {k2,k4,k6,k8}` selects a measured per-layer preset
  without a profile file, derives `--ep-shadow-experts` from the preset's
  hottest layer when unset, rejects an explicit cap below that hottest layer,
  and can accompany a counts or `expert_ids` profile but not a profile that also
  defines `shadow_experts`. Profiles fail
  closed on missing files, malformed JSON, non-finite counts/biases, duplicates,
  or out-of-range IDs. When `--expert-scale-compression csf` is active on
  shadowed layers, `DeepSeekWeightLoader` repacks compact CSF scale payloads
  into fixed-capacity per-slot sub-arenas (`record_capacity = max(16,
  align16(max_global_slot_exceptions))`, W13 `sections=2` / `rows=2304`, W2
  `sections=1` / `rows=5120`, unsigned `uint32` `page_bases` rebased to
  `slot * record_capacity`), registers `nvfp4_csf.{first,second}.scales.storage`
  in `CONTAINER_FIELDS`, and emits signed `TARGET_WEIGHT` manifest lists
  `ep_shadow_csf_w13_record_capacity` and `ep_shadow_csf_w2_record_capacity`
  (plus `ep_shadow_layer_experts`, and `ep_shadow_layer_experts_preset` with a
  canonical `ep_shadow_profile_sha256` when a preset flag is used) so Ember can
  validate and run
  6-plane P2P CSF shadow swaps with `page_bases` rebasing. The DP-EP
  qualifier (`qualify/deepseek41_dp_ep.py`) validates every rank's
  `memory_report` shadow metadata against the resolved configuration: reported
  `ep_shadow_experts` and `ep_shadow_layer_experts` must match, CSF shadow
  exports must report aligned signed capacities (`>= 16`, divisible by 16) on
  active layers and `0` on `K_l = 0` layers with a consistent quantization, and
  ranks must agree; the audited values are recorded under `dp_ep_audit` in the
  candidate report and exported as top-level shadow fields in the qualification
  report. Offline profile
  planners live under `scripts/`: `deepseek41_elastic_shadow_budget.py`,
  `deepseek41_shadow_profile.py`, `deepseek41_shadow_balance.py`, and
  `deepseek41_shadow_wave.py`.
- **Elastic shadow presets (`hyperflare_recipes/recipes/deepseek41/shadow_presets.py`,
  `scripts/deepseek41_shadow_presets.py`):** Pure-stdlib canonical per-layer
  shadow budgets for the 40 DeepSeek V4.1 MoE layers: `k2`, `k4`, `k6`, and `k8`
  average `K=2/4/6/8` slots per layer (80/160/240/320 total slots). `k2` is the
  measured elastic allocation from the v0.4.0 reference export
  `ep-shadow-auto-2661/health-post-c128.json` receipt, with zero slots on cold
  layers L30, L31, L33, L35, L38, and L39; `k4`/`k6`/`k8` preserve those zero
  layers and apportion slots proportionally from the same measured vector under
  the 16-slot per-layer cap. `preset_layer_budgets(name, num_layers=40,
  max_per_layer=16)` returns the immutable budget tuple, `preset_profile(name)`
  and `preset_profile_json(name)` return the canonical profile dictionary and
  deterministic JSON bytes, and `scripts/deepseek41_shadow_presets.py --preset
  k4 [--output FILE]` materializes a profile while `--list` reports preset
  totals, zero layers, and profile digests. Prepare-time CSF capacity inspection
  registers capacities under the resolved per-layer budget key so zero-slot
  cold layers keep signed manifest capacity entries at `0` instead of falling
  back to header inference. Preset and budget-only exports emit
  `ep_shadow_selection="router_correction_bias"` with the digest as budget or
  file provenance rather than profile-selection identity; Ember admits that
  combination only with the matching Ember boot-attester support (`a1209d29`), which is a required boot
  prerequisite, while bare Ember `main` requires selection `"profile"` for any
  digest. A profile file emits selection `"profile"`. CPU contract tests cover
  preset validation, recipe
  manifest emission, prepare-time capacity registration, and script output;
  multi-GPU export and serving execution with the preset flag are unrun checks.

## `deepseek4` (`deepseek-v4-flash`)

- **Checkpoint and topology:** `local-inference-lab/DeepSeek-V4-Flash-Vision-Exp-lossless-CSF`
  (149.4 GiB stored / 149.3 GiB device, TP2/TP4, 1,048,576-token context,
  `SamplingDefaults(temperature=1.0, top_p=0.95, top_k=-1)`). Includes vision
  and checkpoint-integrated DSpark (5 drafts, packed 128-row cap, 64-graph
  budget); no offloaded Engram tables. Rejects numeric `reasoning_effort`.
- **Cache layout:** 256-token logical pages (64 C4 latent records + FP8
  retrieval index, or two C128 dense-history records; FP8/BF16 payloads with
  scale footer). Legacy 128-token V4 cores are incompatible and must be
  re-exported. Bidirectional image spans stay within one prefill chunk.
- **DGX Spark TP2:** Exceeds one Spark's DRAM; runs TP2 or TP4 across Sparks
  over RoCEnante. At TP2 concurrency 16 with 8,192-token chunks on GB10, fixed
  allocations take 85.3 GiB/rank with 14.4 GiB KV cache at the 4 GiB reserve
  (image requests and four-Spark TP4 are unqualified on GB10).
- **Flags:** `--draft-head-quantization`, `--markov-head-quantization`, and
  `--no-stream-overlap`.

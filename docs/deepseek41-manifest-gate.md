# DeepSeek V4.1 pre-pack manifest completeness gate

`scripts/deepseek41_manifest_gate.py` checks that every active DeepSeek V4.1
export option in its flag matrix has the required non-null, typed
`PreparationManifest` fields. It runs offline, not inside the exporter. It
complements two existing offline audits without replacing either:

- `scripts/deepseek41_lossless_preflight.py` rejects lossy precision and verify
  profile settings after values are present.
- `scripts/deepseek41_shadow_manifest_audit.py` audits shadow vector, preset,
  digest, and CSF capacity values in exported metadata.

The pre-pack gate catches the separate failure mode where a requested option is
silently absent from the signed manifest, or where an active flag and the
manifest disagree. The audit is pure Python and uses no torch, b12x, ignition,
or GPU runtime.

## Inputs and result

Each JSON input must be a regular file (not a FIFO or device) and fit within
128 MiB before and after decompression. The reader pins the opened file's
device, inode, size and timestamps so a concurrent rewrite or truncation fails
as invalid input instead of hashing a changing snapshot.

The positional manifest path may be a plain or gzip-compressed `inspect.json` or
`manifest.json` payload, or a mapping with a `parameters` list of
`name`/`value` entries, typed `key`/`value` entries, or flat manifest
parameters. When present, scopes must match the recipe. Nested `manifest`,
`metadata`, `preparation`, `parallelism`, `parallelism_ep_shadow`, `ep_shadow`,
and `speculation` objects are read. Repeated JSON fields, duplicate parameter
entries, and conflicting declarations across sources fail closed.

For Ember inspection rows, `attention_parallel=dp` and `expert_parallel=ep`
identify DP-EP. The world sizes must agree. Unlike preparation parameters,
an inspection must include `ep_hetero_recv_tokens` even when it is zero.
Omit inactive narrow fields. A null `narrow_mode` or `dp_ep_narrow_lanes`
is not an emitted inspection value. The gate reads nested `cp_prefill`,
`cp_sharded_kv_decode`, `narrow_mode` and `ep_shadow` fields and checks
repeated lane counts and capacities. Use the signed preparation parameters
for flags that Ember does not display. An inspect row alone cannot prove that
a hidden preparation field was exported.

The optional `--argv PATH` file holds the export argument list (a JSON list of
strings or an object with an `argv` list). The gate also checks the manifest's
`reproduction_args` and `argv` independently. An explicit list cannot hide a
disagreement between the recorded export and the preparation fields.
Unknown export flags are ignored; obsolete flags and abbreviations of
contract flags are rejected.
Explicit and recorded commands are limited to 4,096 arguments, 4 MiB per argument and
16 MiB total, measured in UTF-8 bytes. A parameter list value may contain
at most 65,536 items. These limits also apply to nested list values and
parameters outside the flag matrix. Nested manifest sections, plain list
values and protobuf `list_value` wrappers are limited to 128 levels; deeper
input is rejected as invalid input (exit 2) with a clean error instead of
raising `RecursionError`.
The comma-separated `--graph-allow-list` also has a 65,536-name limit,
including the `--graph-allow-list=...` form. Empty entries and repeated
options are invalid.

```sh
python3 scripts/deepseek41_manifest_gate.py inspect.json.gz --argv export-argv.json
python3 scripts/deepseek41_manifest_gate.py manifest.json --num-layers 40
python3 scripts/deepseek41_manifest_gate.py inspect.json --csf
python3 scripts/deepseek41_manifest_gate.py inspect.json --no-csf
```

`--csf` and `--no-csf` select the required shadow scale mode when the input
omits `expert_scale_compression`, as Ember inspection rows do. They are
mutually exclusive and conflict with an explicit metadata declaration. Without
either flag, omitted metadata uses the recipe CSF default.

The command prints a JSON object with `ok`, `issues`, `active_flags`,
`required_keys`, and `manifest_dp_ep`. It exits `0` when the manifest satisfies
every active flag contract, `1` when issues are found, and `2` for invalid
input.

## Audited contract

The flag-to-key matrix is public as `FLAG_MANIFEST_KEYS` in
`hyperflare_recipes/recipes/deepseek41/manifest_gate.py`. It covers the
DeepSeek V4.1 DP-EP, elastic shadow, W4A4_MX, prefill DMA, TBO, CP/narrow,
packing, speculation, and precision export flags whose keys
`DeepSeek41Parameters.manifest_parameters` emits. Default-off keys remain
omitted when their flag is inactive.

Key rules include:

- `--dp-ep` requires `dp_ep=true`, non-null `ep_dispatch_codec`,
  `ep_combine_codec`, `ep_expert_layout`, and positive `ep_max_local_tokens`;
  DP-EP metadata present while `dp_ep` is inactive is stale.
- Requested codecs and layout must match the manifest declarations, prefill
  codecs cannot be wider than their base codec, and `mxfp4` prefill dispatch
  requires `prefill_w4a4_mx=true`.
- `--prefill-w4a4-mx-p1-only` requires `prefill_w4a4_mx=true`;
  `--draft-w4a4-mx` additionally requires `dp_ep=true`.
- `--dp-ep-verify-w4a4-mx` requires `dp_ep_verify_w4a4_mx` and
  `dp_ep_verify_w4a4_mx_min_tokens` in `[1, 4096]`; the P1-only option requires the base
  verify option.
- Shadow exports require `ep_shadow_experts`, an explicit
  `ep_shadow_selection`, and the shadow audit then checks the elastic layer
  vector, preset identity, profile digest format, and signed CSF record
  capacities for every active layer.
- TBO flags require their boolean and floor keys; `dp_ep_tbo_reserve_sms` and
  non-default verify floors require active TBO, and `dp_ep_coexec_prefill`
  requires `ep_hetero_recv_tokens >= 512` plus a positive coexecution maximum.
- CP prefill requires `dp_ep_cp_prefill`, zigzag, group sizes, and maximum;
  CP sharded-KV decode requires narrow mode, group size, and capacities.
  Ember accepts only two or four ranks for these CP modes. When both modes are
  active, the sharded-KV group size must be one of the declared CP prefill
  group sizes, matching Ember's `CpPrefillContract::supports_group` admission
  check. Three narrow lanes round up to a four-request graph in the recipe,
  but Ember rejects capacities larger than the lane count. The gate reports
  that mismatch.
- Narrow DMA MXFP8 requires stream overlap enabled (`stream_overlap=true`
  when present; omitted means enabled); stale `dp_ep_cp_zigzag=true`
  without `dp_ep_cp_prefill=true` is rejected.
- `--steering-sidecar` must match `steering_sidecar`. Check each deployment
  against its own replay command. `--enable-offload` requires
  `tiered_moe_offload`, and an explicit predictor or weights path must match
  that deployment. The command must include `--enable-offload` for
  `--offload-only`, non-auto predictors or predictor weights. Shared extents
  alone do not require offload. `--offload-only` and `--offload-extents-dir` are not
  manifest keys. DP-EP cannot use tiered offload or shared extents.
- Specification/packing flags require their manifest keys only when active;
  default-off omissions are accepted. `packed_grammar_mask` and positive
  `split_speculative_drafts` require `speculative_schedule` to be `split` or
  `both`. Positive `sa_extension_depth` requires `dp_ep=true`, a split or both
  schedule, and a total draft depth no larger than 15 when
  `split_speculative_drafts` is positive; when `split_speculative_drafts` is
  omitted or `0` (where the recipe resolves `speculation.draft_tokens`, which
  is not a manifest key), the gate enforces the conservative minimum-1
  learned-depth bound `sa_extension_depth <= 14`.
- `dp_ep` cannot accompany `row_shard_prefill`, `row_shard_attention`, or
  `speculation.vocabulary_parallel_sampling`; compressed `prefill_dma_codec`
  modes cannot accompany `dp_ep_narrow_dma_mxfp8`.
  `speculation.vocabulary_parallel_sampling` and
  `proposal_probabilities_dtype=bfloat16` cannot accompany
  `speculation.markov_head_quantization=nvfp4`, and bfloat16 proposal
  probabilities cannot accompany vocabulary-parallel sampling.
- Ember `ParallelismContract::to_json` always emits `ep_ping_pong`; the
  DeepSeek V4.1 recipe exports ping-pong disabled, so the gate rejects
  `ep_ping_pong=true` and `inspect_issues` fails closed when paired runtime
  inspection reports ping-pong enabled.

## Qualification and limits

CPU contract tests in `tests/recipes/test_deepseek41_manifest_gate_static.py`
cover complete manifests, missing and null keys, type errors, flag/manifest
conflicts, stale metadata, shadow audit composition, and CLI exit codes.
`tests/lint/test_deepseek41_manifest_gate_value_depth.py` covers the 128-level
manifest/value nesting bounds and clean CLI exit 2 on deeply nested inputs. The
gate checks manifest metadata only. It does not run an export, prove GPU
execution, or replace the lossless-policy and live serving qualifications.

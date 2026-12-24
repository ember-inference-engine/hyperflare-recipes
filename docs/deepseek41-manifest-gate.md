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

Each JSON input must fit within 128 MiB before and after decompression.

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
parameters outside the flag matrix.
The comma-separated `--graph-allow-list` also has a 65,536-name limit,
including the `--graph-allow-list=...` form. Empty entries and repeated
options are invalid.

```sh
python3 scripts/deepseek41_manifest_gate.py inspect.json.gz --argv export-argv.json
python3 scripts/deepseek41_manifest_gate.py manifest.json --num-layers 40
```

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
  Ember accepts only two or four ranks for these CP modes. Three narrow
  lanes round up to a four-request graph in the recipe, but Ember rejects
  capacities larger than the lane count. The gate reports that mismatch.
- `--steering-sidecar` must match `steering_sidecar`. Check each deployment
  against its own replay command. `--enable-offload` requires
  `tiered_moe_offload`, and an explicit predictor or weights path must match
  that deployment. The command must include `--enable-offload` for
  `--offload-only`, non-auto predictors or predictor weights. Shared extents
  alone do not require offload. `--offload-only` and `--offload-extents-dir` are not
  manifest keys. DP-EP cannot use tiered offload or shared extents.
- Specification/packing flags require their manifest keys only when active;
  default-off omissions are accepted.

## Qualification and limits

CPU contract tests in `tests/recipes/test_deepseek41_manifest_gate_static.py`
cover complete manifests, missing and null keys, type errors, flag/manifest
conflicts, stale metadata, shadow audit composition, and CLI exit codes. The
gate checks manifest metadata only. It does not run an export, prove GPU
execution, or replace the lossless-policy and live serving qualifications.

# DeepSeek V4.1 export-to-Ember seam smoke

`scripts/deepseek41_seam_smoke.py` checks the offline metadata seam between a
DeepSeek V4.1 export and the Ember runtime before waiting for a full export
window. The default fixture is a deterministic two-layer stub manifest written
to a clean temporary directory. No sibling `config.json` exists in any
directory Ember searches beside a package: the package directory, its parent,
or its grandparent.

## Offline fixture

`build_stub_manifest` emits a JSON projection of the preparation parameters that
an active DP-EP export carries. The projection has `model` geometry
(`deepseek-v4.1-flash`, layer count, routed expert count, `topk`) and a
`parameters` list of `{name, scope, value}` entries. The default two-layer
fixture sets `dp_ep=true`, lossless codecs (`ep_dispatch_codec=mxfp8`,
`ep_combine_codec=bf16`), `ep_expert_layout=interleaved`, a positive
`ep_max_local_tokens`, `expert_scale_compression=csf`, and
`ep_shadow_experts=0`. Active shadow metadata is omitted when the shadow cap is
zero, so `--ep-shadow auto` has no runtime shadow tables to discover.

The smoke requires a clean directory to rule out accidental reliance on a
sibling `config.json`. This is a test condition, not an Ember admission rule.
With `--ep-shadow auto`, the observer needs a non-deterministic dual-mode
boot with a registered adaptive rank or shadow tables. A wide-only boot
can skip the probe. When armed with tables, the probe can infer top-k
without a sibling file for the 384-expert, 40-layer DeepSeek V4.1 geometry.
The offline fixtures check metadata only; a successful live boot does not
by itself prove the observer ran.

Ember's exported shadow contract fixes capacity vectors at 40 layers. A stub
with `--shadow-experts N` therefore requires `--num-layers 40`; the smoke rejects
active shadow metadata on the two-layer stub instead of emitting a manifest
Ember would refuse. With 40 layers, the fixture carries non-null
`ep_shadow_selection`, `ep_shadow_csf_w13_record_capacity`,
`ep_shadow_csf_w2_record_capacity`, and `ep_shadow_csf_quantization`.

The smoke runs three offline checks:

- `sibling_config_absent` lists the three Ember candidate paths and rejects any
  existing `config.json`.
- `manifest_contract` checks required non-null typed parameters for active
  DP-EP options and rejects stale shadow metadata while shadow is disabled.
- The manifest is passed to `scripts/deepseek41_lossless_preflight.py::audit`
  and `hyperflare_recipes/recipes/deepseek41/shadow_manifest_audit.py::audit_shadow_manifest`
  so codec/switch policy and shadow capacity rules keep one implementation.
- `hyperflare_recipes/recipes/deepseek41/manifest_gate.py::audit_export_manifest`
  also audits the manifest for missing replay-required keys, stale DP-EP fields,
  invalid declarations, and cross-field conflicts, so the seam does not accept
  a manifest that the pre-export gate rejects.

## External package stages

The registered recipe requires a 40-layer checkpoint. The two-layer fixture
cannot be exported by that recipe and is not evidence of a live boot. Use a
prepared DP-EP package for the three-minute check:

```sh
python3 scripts/deepseek41_seam_smoke.py \
  --package "$PACKAGE" --publisher "$PUBLISHER" \
  --ember "$EMBER" --gpus 0,1,2,3 --shadow-experts 4
```

Use the package's actual shadow cap, or omit it for a package without shadow
tables. `--manifest` accepts a `deepseek41` preparation with typed
`key`, `scope`, and `value` entries or a projection in the offline fixture
format. Typed preparation value nesting is bounded at 64 levels; deeper
`list_value` input is reported as a manifest issue instead of raising.
The full recipe omits the cap when shadows are disabled. The smoke
compares supplied parameters against the inspected layout, codecs, capacity,
CP groups, sharded KV settings, narrow lane cap and shadow fields. The live
health response must match the entire parallelism contract. Inspection also
prints a receive-token ceiling and per-rank and fleet concurrency summaries
that health does not include. The smoke excludes these display fields.
Active shadow packages use the CSF checks by default. For native
scales, supply `--manifest` with `expert_scale_compression` set to `native`
or `none` and no CSF metadata. Ember does not report the scale mode, so
missing capacities alone do not establish that the export used native scales.

The smoke reads the public publisher profile before export. Supply one
object or a one-entry array with an explicit printable `namespace` and
a `public_key` of exactly 32 integer bytes, not all zero. The smoke
passes a temporary snapshot of those two fields to both Ember stages
and requires inspection to report that namespace and the SHA-256
fingerprint of the key. The report records the fingerprint, not the key.
This prevents silent truncation or padding of a malformed profile.
It does not establish publisher trust or implement signature verification.

For an external package or a converted ignition package, the smoke first
audits the export container on CPU with the existing final package gate
(`hyperflare_recipes/recipes/deepseek41/export_package_gate.py`). It audits an explicit
package file or `model.safetensors` inside a package directory, including
header framing, required metadata tensors, payload coverage, and companion
headers. A container failure fails before `ember inspect` or `ember serve`
starts; an empty directory without a primary file records a skipped container
check. The result is in `checks.package_container`.

The package must have a signed content ID. `ember inspect --json
--require-content-id` must verify that ID with the supplied publisher before
`ember serve --contract --ep-shadow auto` starts. The seam requires both
`content_id` and `content_recomputed_id` to equal the same canonical 64-character
lowercase hexadecimal SHA-256 string that Ember emits, rejecting malformed IDs
even when `content_verified` is true. Before serving, the smoke
attests the inspected served graph catalog on CPU: every served graph must
match its supported name and geometry, a declared packed tool mask must have
valid planes and split-graph geometry (`packed_tool_mask.state == "declared"`),
and a manifest that requests `packed_grammar_mask` requires that declaration.
An absent mask is accepted only when the manifest does not request one; an
incomplete or malformed mask fails before `ember serve` starts. For a split SA
extension, pass `--sa-extension-depth D` or supply `sa_extension_depth` in the
manifest (default zero) so the mask width and verify graph names are checked
against the extended geometry. The loopback `/health` response must report
`serving`, matching DP-EP settings, seeded graphs,
a completed or inactive self-test and Engram warm state `done` or `off`.
The smoke waits for deferred graph seeding and active warming. A permanent
lazy graph or unsettled Engram fails this stricter readiness check.
Inspection and `/v1/models` must both match `--model-id`, which defaults
to `deepseek-v4.1-flash`. Supply the exact expected ID for a renamed export.
This checks readiness, not generation quality or adaptive shadow swaps.

To include export and conversion, replace `--package "$PACKAGE"` with
`--ignition "$IGN" --checkpoint deepseek-v4.1-flash --config "$CONFIG"`.
Ignition must report one `Exported cache entry: PATH`. The runner invokes
`ignition convert PATH --form packed --output ...` in a fresh bundle and
uses the same configuration for both steps. Supply the publisher that signed
the converted package. Add export arguments with `--ignition-arg=...`.

The readiness check waits through connection refusal and Ember's HTTP 503
`starting` self-test state. A failed self-test or drain stops the run.
Each loopback `/health` and `/v1/models` response body is capped at 4 MiB;
an oversized response fails the stage before JSON parsing.
Shutdown allows up to 12 seconds for Ember's ten-second stop and worker
cleanup, within the remaining deadline.

All stages share `--timeout` (default and maximum 180 seconds). Cold export
or verification of a full package may exceed that budget. A timeout, failed
stage, missing prerequisite, mismatched response or forced server shutdown
fails the live run. The runner terminates and reaps its child processes.

## Report and exit status

The command prints a sorted JSON report. `ok` is true when all executed checks
pass. `mode` and `live_seam_ran` separate metadata checks from executed external
stages. `checks.sibling_config_absent` records the candidate paths and any
present files; `checks.package_container` records the container audit result,
seal, or a skip reason when no primary file exists; `checks.manifest_contract`
records the seam contract, lossless preflight, shadow audit, and manifest-gate
results; `external` records any export, inspect, or serve stage with status,
return code and elapsed seconds when available. The command exits `0` for a
passing smoke, `1` for seam failures, and `2` for invalid arguments or input
files. Temporary work directories are removed after
the run unless `--keep` is passed or `--workdir` names a caller-owned directory.

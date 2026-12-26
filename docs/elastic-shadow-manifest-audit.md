# Elastic EP shadow manifest audit

`scripts/deepseek41_shadow_manifest_audit.py` checks exported DeepSeek V4.1
`inspect.json` or `manifest.json` metadata against the elastic EP shadow
contract produced by the recipe for Ember. The audit is offline and uses only the Python
standard library; it does not import torch, b12x, or ignition.

## Audited contract

This is a recipe export check, not a general Ember compatibility test.
The recipe uses lowercase digests, includes a digest for uniform profile
selection, and does not emit `first_k` or all-zero elastic vectors. The
audit also requires correct scopes and signed CSF capacities even where
Ember can accept older metadata. Active shadows require 40 layers and
cannot be combined with explicit `dp_ep=false`. A scoped `dp_ep` belongs
to the deployment. Partial inspection rows may omit `dp_ep`; the separate
manifest completeness check verifies requested DP-EP mode.

The input may be a plain or gzip-compressed JSON object carrying a
`parallelism` mapping, a top-level `parallelism_ep_shadow` mapping, a
`parameters` object or list of `{"name", "value"}` or `{"key", "value"}`
entries, `preparation.parameters` from inspect output, or a direct parallelism
mapping. Shadow parameters with an explicit scope must use `target_weight`
(enum `PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT`, number `3`).
Serialized `PreparationManifest`
JSON parameters carry `key` entries whose `value` is a typed protobuf-JSON
wrapper (`{"int_value": ...}`, `{"uint_value": ...}`,
`{"string_value": ...}`, or `{"list_value": {"values": [...]}}`); these
wrappers are unwrapped before validation. A tagged list requires the `values`
object. A scale settings object may contain only `encoding`, with a string
or `null` for native scales. A `null_value` wrapper is treated as
JSON `null`. All declarations of a shadow field must agree across these
sources and nested `ep_shadow` objects, including integer types inside
vectors. Repeated JSON keys, non-finite numbers and duplicate shadow
parameter names are invalid. A materialized preset supplies budgets, not
routing rows. Use `--profile` only for the routing file consumed by the
weight loader, not a budget-only preset.
The CLI reads metadata and the original routing file through a non-blocking
regular-file descriptor, checks the five-field file identity before and after
the read, and re-checks the path identity after close, so FIFO entries and
files replaced while being read fail closed as invalid input. It limits
metadata and the original routing file to 128 MiB each. Gzip metadata must
also fit this limit after decompression.

- `ep_shadow_experts` is the per-layer admission cap in `[0, 64]`. A disabled
  export (`0` or absent) must not carry stale shadow selection, profile,
  layer-budget, or capacity fields.
- `ep_shadow_layer_experts`, when present, is the 40-layer elastic budget
  vector. It requires a cap of at most 16, entries in `[0, ep_shadow_experts]` and at
  least one nonzero layer. Layers with budget `0` allocate no shadow map or
  CSF scale sub-arena.
- A CSF shadow export (`expert_scale_compression="csf"`, including the
  DeepSeek V4.1 default when the field is omitted) must carry both signed
  `ep_shadow_csf_w13_record_capacity` and
  `ep_shadow_csf_w2_record_capacity` lists aligned with the resolved 40 layer
  budgets. Capacities must fit unsigned 32-bit integers. Active layers require
  positive capacities that are multiples of 16
  and at least 16; `K_l=0` layers require exactly `0`. Missing signed
  capacities fail the audit because Ember would otherwise fall back to
  runtime header inference.
- Native scales (`native`, `none`, or JSON `null`) must not carry CSF
  capacities or quantization. Unknown encodings fail. `--csf` and `--no-csf`
  select the expected mode when omitted and must agree with explicit metadata.
- `ep_shadow_selection`, when present, is `router_correction_bias` or
  `profile`. A digest or budget vector requires explicit selection. With
  `router_correction_bias`, a digest requires a layer vector.
- `ep_shadow_profile_sha256`, when present, is 64 lowercase hexadecimal
  characters. Profile selection requires it even with a uniform slot count,
  as do a named preset (`ep_shadow_layer_experts_preset`) or an elastic vector.
  Named presets (`k2`, `k4`, `k6`, `k8`) require the exact canonical layer
  vector, not just its total. Router-bias selection also requires the canonical
  preset digest. For profile selection, pass `--profile` to verify the original
  file bytes, per-layer expert IDs or routing counts, and optional layer
  budgets. Without that file the audit checks the external digest format only.
  A ranking profile may accompany a preset, but cannot also specify budgets.
  Active layers need a nonempty ranking or a positive count. With an
  `ep_world_size` in inspection output or `--world-size`, every rank needs
  at least one remote choice. Use `--expert-layout contiguous` for a
  contiguous export without recorded layout; the default is interleaved.
  Sparse rankings need not fill every slot. Zero-budget layers may be empty.
  For a `rank_expert_ids` profile, supply the export world size in metadata
  or with `--world-size`. The profile must declare the same `world_size`
  and `expert_layout`. Each layer needs one list per source rank, with
  exactly the budgeted number of distinct remote IDs, including an empty
  list per rank for a zero budget. This offline check does not add support
  for loading rank-specific profiles to older exporters.
- `ep_shadow_csf_quantization`, when present, is `mxfp4` or `nvfp4`.

## Usage and result

Pass the planner's routing profile to `--ep-shadow-profile` during export.
Audit the exported metadata, not the planner file: `shadow_experts` in the
profile is a layer vector, whereas `ep_shadow_experts` in the export is a cap.

```sh
python3 scripts/deepseek41_shadow_manifest_audit.py inspect.json.gz
python3 scripts/deepseek41_shadow_manifest_audit.py inspect.json.gz --profile routing.json --world-size 4
python3 scripts/deepseek41_shadow_manifest_audit.py manifest.json --num-layers 40
```

The command prints a JSON report with `ok`, `issues`, `shadow_experts`,
`layer_budgets`, `active_layers`, `zero_layers`, `csf`, `profile_sha256`,
`preset`, and validated `capacities`. It exits `0` when no issues are found,
`1` when the exported metadata violates the contract, and `2` for invalid
input, including a routing profile supplied in place of exported metadata.

The audit validates metadata only. It does not prove that a live export
serves shadow swaps on GPU; that requires an exported core and the target
GPU qualification run.

The DP-EP qualifier checks the declared cap as well as each layer budget.
Uniform exports allow up to 64 experts per layer. With an explicit layer
vector, the cap cannot exceed 16, even if every layer uses fewer slots.
At least one layer must be active, and no layer can exceed the declared cap.

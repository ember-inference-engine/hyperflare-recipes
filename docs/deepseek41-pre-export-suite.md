# DeepSeek V4.1 composed pre-export gate suite

`scripts/deepseek41_pre_export_suite.py` runs the existing offline DeepSeek
V4.1 export audits as one deterministic receipt. It is an orchestrator only:
it invokes the same contract checks as the standalone tools and adds no new
policy or threshold.

| Gate | Existing implementation | What it checks |
| --- | --- | --- |
| `export_argv` | [Manifest gate](deepseek41-manifest-gate.md) | Checks explicit export options before metadata exists. With metadata, `manifest_completeness` includes this check. |
| `manifest_completeness` | [Manifest gate](deepseek41-manifest-gate.md) | Compares requested flags with active typed preparation fields. |
| `lossless_policy` | `scripts/deepseek41_lossless_preflight.py::audit` | Lossless codec/switch defaults, lossy opt-ins and profile deviations, grouped rank coverage, and shortened flag spellings. |
| `shadow_manifest` | `scripts/deepseek41_shadow_manifest_audit.py` over `hyperflare_recipes/recipes/deepseek41/shadow_manifest_audit.py::audit_shadow_manifest` | Elastic EP shadow cap, layer budgets, selection/profile digest, preset identity, CSF capacity lists, and stale metadata when shadow is disabled. |
| `prepack_leak` | `scripts/deepseek41_prepack_leak_gate.py` over `hyperflare_recipes/recipes/deepseek41/prepack_leak_gate.py::audit_prepack_allocations` | Unreferenced device VMM allocations whose stored bytes exceed 4 MiB, or whose zero-stored mapping exceeds 16 MiB, in a supplied export-plan allocation report. |

The suite is pure Python standard library and never imports `torch`, `b12x`,
or `ignition`. It reads plain or gzip-compressed JSON and rejects duplicate
keys, non-finite numbers and null inputs before either gate runs. Each JSON
input is limited to 128 MiB both on disk and after decompression. A routing
profile is not exported metadata. An argv report must contain a recognized
policy source; an empty argv list requests the recipe defaults.
In an explicit `--argv` report the suite checks each command separately,
including `model.candidate.argv` and `memory_report.ranks[].argv`. A clean
outer list cannot cancel a stale nested request. Supply qualification
reports containing forwarded rank-local arguments as `--metadata`, not
as a list of export requests.

For two-strip prefill, the resolved single-strip token limit must stay
below the 1024-token threshold. The coexec prefill limit cannot exceed
the heterogeneous receive budget, which must be at least 512 tokens.

Use the original export arguments, not the rank-local arguments forwarded
by qualification. With DP-EP, use `--max-concurrency-per-rank` instead of
`--max-concurrency`. Replace `--dp-ep-narrow-lanes` with
`--dp-ep-narrow-max-fleet-concurrency`, `--split-speculative` with
`--speculative-schedule`, and `--packed-grammar` or `--grammar-continuation`
with `--packed-grammar-mask`.

With `--metadata`, pass `--predispatch-receipt FILE` to check the seven-field
JSON result of `ignition.preparation.rebuild_manifest`. Supply the expanded
preparation's nonempty `parameters` and `reproduction_args` arrays. The gate
requires `ok: true` and `recipe: "deepseek41"` and recomputes argument count,
maximum and total UTF-8 argument bytes, parameter count and graph selector
count. The original export command can have fewer arguments. Matching counts
do not authenticate the receipt or prove that the native command ran.

Use `--graphs FILE` for a strict served-name check on `ember graphs --json`
rank views or `ember inspect --json` execution graphs. The gate checks
each view for duplicate names, validates speculative bounds and CP alignment,
and compares scheduler dimensions with the names. `decode8` and `cp4_decode8`
require eight lanes and one token. `prefill4096` requires one lane and 4096
tokens. Grouped `packed_prefill8x16` specifies both dimensions and permits
a packed capacity of zero or 16.
For `execution.graphs`, supply complete scheduler rows with a served kind,
`general` sampling and integer capacities. Speculative rows must agree with
the named batch, width, draft count and packed capacity. Rank file listings
do not carry those dimensions and receive name checks only. Ember still
checks semantic bindings, including conditional confidence widths.
It ignores tuning graphs and the numeric directory count by default. Different
rank name sets are reported, not automatically rejected. With `--inspect`, both
documents must identify the same package. This opt-in check covers known
DeepSeek graph families, not every graph Ember might load.
Ranked `rank_views` documents may select a subset of ranks, but when a
top-level `ranks` count is present it must be a positive integer and every
rank view rank must be below it.

To pin the total captured graph count, add `--expected-graphs N` (for example
`277` for the full DeepSeek V4.1 export), matching Ember export-kit
`run.sh`'s `EXPECTED_GRAPHS` check on `inspect.directory.graphs`. The optional
`expected_graphs` gate reads a nonnegative integer `directory.graphs` from
`--inspect` and, when supplied, from an inspect-shaped `--graphs` document.
A different count or disagreement between the two sources fails the receipt;
a missing, non-integer, or negative count (or neither source supplying one)
is invalid input. Without `--expected-graphs`, the numeric count remains
unchecked.

Use `--graphs inspect.json --check-tuning` to check startup tuning before
serving. Each tuned buffer must name its sole producer. The referenced
list must follow producer declaration order, even when bindings appear
in another order. Unused producers are allowed. The parsed contract must
cover served graphs and match the prepared version. The directory may
contain more graphs than the served and tuning catalogs combined.
Rank file listings lack these declarations. Ember still checks physical
buffer layouts, request-state overlap and the signed contract.

For a split grammar export, use `--graphs inspect.json --require-packed-tool-mask`.
The gate requires a declared mask, null layout and geometry errors, both
proposal and verify graphs, and matching counts, batch bounds, int32 plane
shapes and byte capacities. Pass `--mask-vocabulary N` to check words per
row and `--sa-extension-depth D` for an extended verify width (default zero).
Ember checks the strides, which the JSON row does not expose. Without the
mask requirement, legacy packages with no `execution.packed_tool_mask` row
still pass, and an `absent` row is accepted. Any present `declared` row is
validated by the same checks even without the requirement, while `incomplete`
or unknown states and non-object rows fail closed.

For a staged export, add any of these input checks to a command receipt:

- Explicit and recorded `--graph-allow-list` values must contain unique,
  nonempty names without whitespace, control characters or path separators.
  This applies even when no selector file is supplied.
- `--selector FILE` checks unique comma-separated graph names against every
  requested and recorded export. `--selector-sha256 HEX` pins the raw file.
- `--forwards DIR --forward-manifest FILE` checks top-level `.bin` files
  against a `sha256sum` list of basenames. Symlinks, donor files and nested
  or empty binaries fail. The report records whether `guards/` exists.
  This is an independent staging root, not the export directory.
- `--export-toml FILE` requires the same `--config` on every command,
  export-kit default autotuning and all five export paths. Relative paths
  resolve from the current directory. `--run-dir DIR` checks the parent
  of staging and prefix paths. `--kernel-cache-source` and `--core-cache-source`
  reject reuse of the named source directories as destinations.
  A single `--check-caches` receipt requires the same `--graph-allow-list`
  on every command, or none on any command, even without a selector file.
- With that TOML, `--check-caches` checks for nonempty kernel preparation
  JSON or SQLite files and paired WAL/SHM files. Symlinks and non-regular
  preparation artifacts, core cache refs or carriers fail. `--cache-model REPO`
  additionally checks the model ref and nonempty carrier in the core cache,
  under `graph-subsets` when a selector is active. The report includes
  the resolved ref. Pass `--expected-cache-ref REF` to reject a different
  entry even if its carrier exists. This does not verify kernel usability,
  checkpoint identity or the contents of weights.

The `export_inputs` gate records raw file digests for the selector, TOML
and forward manifest. The suite never follows file arguments from a replay
command to discover these inputs.

For a reuse request, add `--seed core.json` to `--metadata preparation.json`.
Both inputs need nonempty scoped `parameters` lists, either at the top level
or under `preparation`. The `weight_reuse` gate compares DP-EP mode and all
target-weight fields, including keys outside the flag matrix. If the request
uses draft weights, their fields must also match. A target-only request can
reuse a seed with draft weights. Differences require a fresh payload. Missing
or unknown scopes invalidate the comparison; argv alone cannot establish
compatibility. This checks parameter agreement, not checkpoint identity.

`--require-provenance` checks the DeepSeek recipe, source identity and
`ignition export` replay command. Remote checkpoints need a matching
`repository@revision`; local checkpoints record a basename and no revision.
With `--inspect`, the suite compares any preparation or rebuild records
present, including those in `deployments`. Ember normally supplies only
the resolved parallelism, so `inspection_records_compared` is zero and
provenance comes from the required metadata alone. The package still has
to pass the independent parallelism check. These checks do not
authenticate the checkpoint or prove two local directories have equal bytes.

`--env-names PATH` checks a JSON array of variable **names** recorded for
the export, not the shell that runs the audit. Do not supply values. The
export-kit settings `FLARE_BIN`, `FLASHINFER_REPO`, `FLASHINFER_SHA` and
`FLASHINFER_TREE` are permitted. Other `B12X_`, `FLARE_` and `FLASHINFER_`
overrides require `--allow-env NAME`. Trace, debug, dump, profile and log
overrides cannot be allowed. The receipt binds the supplied list, not its
completeness.

## Usage

```sh
# Check export argv and the final exported metadata together.
python3 scripts/deepseek41_pre_export_suite.py \
  --argv export-argv.json \
  --metadata manifest.json.gz \
  --output pre-export-receipt.json

# Compose the pre-pack allocation leak gate into the same receipt.
python3 scripts/deepseek41_pre_export_suite.py \
  --metadata manifest.json --prepack-report export-plan.json.gz

# Compare the signed preparation fields with the package Ember actually opens.
python3 scripts/deepseek41_pre_export_suite.py \
  --metadata preparation.json --inspect inspect.json.gz

# Pin the full 277-graph inspected catalog alongside metadata.
python3 scripts/deepseek41_pre_export_suite.py \
  --metadata inspect.json.gz --expected-graphs 277

# Check only post-export metadata; a shadow-only manifest skips the policy gate.
python3 scripts/deepseek41_pre_export_suite.py --metadata inspect.json
```

`--prepack-report FILE` audits a plain or gzip-compressed export-plan
allocation report with the same fail-closed rules as the standalone pre-pack
leak gate and records the file hash under `inputs.prepack_report`. It can be
paired with `--argv`, `--metadata`, or both.
`--argv` and `--metadata` are each optional, but at least one must be supplied.
When both are present, policy fields in both inputs are audited independently so
a clean argv cannot mask a lossy export report. `--num-layers`, `--csf`, and
`--no-csf` are forwarded to the shadow manifest audit with the same meaning as
the standalone script. `--output` creates a new receipt file and refuses to
overwrite an existing one.

Use `--inspect` with preparation metadata that declares `dp_ep`. The
`inspect_consistency` gate checks the resolved topology, codecs, layout,
local and heterogeneous token limits, narrow lanes, CP catalogs, streaming
BAR1 and shadow metadata against a separate Ember `parallelism` row.
It applies Ember's legacy single-strip TBO clamps and treats omitted optional
counters as zero. It never uses inspection to fill missing preparation keys.
The receipt records both file hashes. This comparison cannot verify flags
that Ember does not expose.

## Receipt and exit codes

The command prints canonical sorted JSON (`indent=2`, trailing newline) with:

- `schema_version`: `1`.
- `ok`: true when no gate failed or was invalid.
- `exit_code`: `0` pass, `1` gate issue, `2` invalid input.
- `inputs`: supplied path and SHA-256 of the exact input bytes (including gzip
  headers) for `argv` and `metadata`, or `null`.
- `gates.manifest_completeness`: status, issues and, when checked, active
  flags and required keys. Without metadata, or with only shadow fields and
  no argv, this gate skips. A skip does not certify the complete manifest.
- `gates.lossless_policy`: `{status, issues}` where `status` is `pass`, `fail`,
  `invalid` (malformed policy input), or `skipped` (only metadata was
  supplied and it did not contain lossless policy fields).
- `gates.shadow_manifest`: `{status, issues, audit?}` where `status` is `pass`,
  `fail`, `skipped` (no `--metadata` supplied), or `invalid`. `audit` is the
  existing shadow audit report when the payload was valid enough to audit.
- `gates.prepack_leak`: `{status, issues, audit?}` present when
  `--prepack-report` is supplied, where `status` is `pass`, `fail`, or
  `invalid`. `audit` is the existing pre-pack leak audit report.
- `issues`: combined `gate/source: issue` strings for quick failure triage.

Exit code `2` covers unreadable input, malformed or duplicate-key JSON,
`--output` overwriting an existing path, excessive command-container or
policy-source nesting (more than 64 report levels — deeper metadata marks
`lossless_policy` invalid and exits `2` with a structured receipt instead of
an uncaught recursion traceback), and invalid shadow-manifest input shape. Exit
code `1` reports contract or policy violations from either gate.

## Scope

This gate catches disconnected or stale export metadata, including shadow
capacity/selection drift, before payload serialization or before serving a
fresh export. It does **not** prove numerical parity, GPU execution, or that an
exported core boots with `--ep-shadow auto`; those require the real
`ignition`/`ember` export and qualification runs described in
[docs/model-preparation.md](model-preparation.md) and
[docs/elastic-shadow-manifest-audit.md](elastic-shadow-manifest-audit.md).

## Wide-Decode Compiler & SM-Contention Guardrails

Paired `nsys` forensics on 4x RTX PRO 6000 Blackwell (`325 W/card`, `+250/+6000 MHz`
VF offsets) comparing `v0.4.0` vs an intermediate `v0.4.1` candidate on identical Ember
binaries established three mandatory rules for every DeepSeek-V4.1 recipe PR:

1. **No `start_combine()` / `flare.snapshot` on single-strip or sequential-strip
   wide decode (`_run_dp_ep_ffn`):** calling `PreparedEpAllToAll.start_combine(ep_out)`
   invokes `_materialize_async_input(ep_out)` -> `torch.ops.flare.snapshot` across
   the full-capacity `bf16[8192, 5120]` (`80 MiB`) buffer on all 40 layers
   (`triton_poi_fused_snapshot_8`: `6.4 GiB/step` serial DRAM copy = `+2.14 ms/step`
   at `C=32`, `+2.36 ms/step` at `C=64`). Always run full `self.shared(normalized)`
   behind `start_dispatch -> finish_dispatch` followed by blocking
   `self.ep_a2a.combine()` on single-strip and sequential-strip DP-EP decode/verify.
2. **No side-stream MLP overlap against `188`-CTA `EpCombinePushLaunch`:**
   `EpCombinePushLaunch` occupies all 188 SMs on RTX PRO 6000 Blackwell; launching
   `shared.forward_down` concurrently on side streams caused `2.0-4.8x` SM contention
   (`+1.0-1.2 ms/step` across `DenseGemmKernel`, `mxfp8FusedActMxfp8Kernel`, and
   `ember_shadow_route_probe`). Isolated 1-GPU microbenchmarks do not surface this
   4-GPU full-SM contention.
3. **Preserve `_ATTENTION_MLA_LIVE_GATING_MIN_TOKENS >= 96`:** lowering single-pass
   MLA live-row gating to `32` pushed `b8w16p48v` (`C=32`) and `b16w16p64v` (`C=64`)
   from `mapped_UnifiedPrefillMGKernel` onto `mapped_live_UnifiedPrefillMGKernel`
   for `+513.2 us` (`+34%`) and `+655.1 us` (`+41%`) across 38 layers.
4. **Pre-full-export check:** before committing a 7.5-hour monolithic export,
   inspect compiled Inductor IR on a mini-export (`b8w16p48v` / `b16w16p64v`) for
   unexpected `triton_poi_fused_snapshot` nodes and run a paired matched-graph
   `nsys` check against the live baseline package.

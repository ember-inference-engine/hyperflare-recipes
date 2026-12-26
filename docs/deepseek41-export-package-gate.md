# Final export package container gate

`scripts/deepseek41_export_package_gate.py` audits the exported primary
safetensors/flare container of a DeepSeek V4.1 package before the package is
accepted or served. A separate JSON report cannot show that the final
file contains the expected manifest or accounts for every payload byte.
This offline check reads the header and the `flare.manifest` and
`flare.locations` tensors from one open file. It does not read weights.
It uses the Python standard library.

If the header lists `flare.body.*` tensors, the gate also checks signed
deployment and rank body references. Pass `--check-external-bodies` to
require the check even when **all** external tensors are missing. Each
reference must resolve to a primary `U8` vector of the declared length
whose stored bytes match the referenced SHA-256. Stored and decoded
lengths must each be between one byte and 128 MiB. The total
declared decoded size, including inline bodies, cannot exceed 1 GiB.
A successful report has `bodies: null` if the check did not run. Ember still
verifies signatures, decompresses frames and checks decoded contents.
Preparation projection still requires inline bodies.

For an export-kit hardlink pack, pass `--core-entry DIR` and the primary
file in the package root. Each payload file must have the same relative
path, device, inode and size as in the core entry. The only added file
must be a nonempty top-level `publisher.json` on a separate inode.
Symlinks and copied payloads fail. Use `--expected-publisher-sha256 HEX`
to pin the publisher file bytes. This does not authenticate the key.
Keep both trees idle and write all receipts outside them. The tree
check is optional and not part of the portable container seal.
Each tree is limited to 65,536 entries and 32 path components, and the
publisher file to 1 MiB. The report lists at most 64 tree discrepancies.

Use `--preparation-out metadata.json` to extract the selected deployment's
parameters from those same bytes. For multiple deployments, supply
`--deployment-id ID`. The new file contains the deployment ID and index,
manifest SHA-256, numeric scopes and typed values. Use it as `--metadata`
for the pre-export suite rather than relying on a separate export log.
Extraction alone does not check recipe policy or replay provenance.

Projection requires a version 2 envelope and package body with matching
package IDs, a 32-byte signer fingerprint and 64-byte signature fields.
It checks SHA-256 commitments to inline deployment and rank bodies,
including rank coverage and deployment names. These checks establish
internal consistency, not signature validity or publisher trust.
The selected deployment must have a nonempty preparation.
Projection rejects duplicate IDs, indices and keys,
ambiguous selections, external bodies, malformed values and missing or
unspecified (zero) scopes. If an output fails, the command removes any
other receipts it created during that invocation.
These requirements apply only to projection. Older packages can pass the
container check without a preparation. Ember still has to verify signatures
and deployment commitments.

The location version must use canonical varint encoding. This is stricter
than Ember's numeric field reader, which also accepts fixed-width integers.

The gate follows the upstream flare container framing documented in
Ember's `crates/ember-core/src/container.rs` and produced by
`tools/abi5-content-id/abi5.py:193-221` (Ember
`c57346ea86`, Apache-2.0):

- an 8-byte little-endian `u64` header length (`0 < len <= 100 MiB`);
- a strict UTF-8 JSON header with no duplicate keys or non-finite numbers;
- `__metadata__.format == "flare-payload"`;
- tensor entries `{dtype, shape, data_offsets}` with supported safetensors
  dtypes, non-negative integer shapes and ordered in-bounds offsets;
- byte lengths matching `product(shape) * dtype_bytes`;
- payload coverage with no overlapping extents, no unaccounted holes, and no
  trailing bytes — explicit `align.*` padding must be a one-dimensional
  `U8` tensor. The check accounts for its byte range but does not read
  padding or verify that its contents are zero;
- required non-empty `U8` `flare.manifest` and `flare.locations` tensors
  (payload-format-2 metadata, `/ref/ember/crates/ember-core/src/payload2/package.rs:12-16`);
  reads/extents of these metadata tensors are bounded at 128 MiB
  (`MAX_METADATA` in Ember `container.rs`) before extracting bytes.

Ember's reader can seek across holes in a container, but a final export
accepted by this gate must account for every payload byte. Expected alignment
is carried by `align.*` filler tensors, so any other gap or trailing byte is a
possible sign of stale payload data. The gate checks filler type and shape,
not the producer's numbering convention, zero contents or 4096-byte header
and payload alignment.

## Optional unmapped reservation argument attestation

Pass `--unmapped-args-gate PATH` to run Ember's CPU post-pack gate
(`tools/export-kit/unmapped_args_gate.py` in the Ember repository) against
the same package after the container and tree checks pass. That gate scans
every captured graph on every rank for 64-bit kernel arguments that point
into a declared reservation without a covering allocation. It runs with
`CUDA_VISIBLE_DEVICES=""` under the current Python interpreter and receives
the resolved primary package path as its only argument.

The report gains `unmapped_args` with `ok`, `error`, `exit_code`, `gate`,
`gate_sha256`, `package`, `summary`, `stdout_sha256`, `stderr_tail` and
`timeout_seconds`. The summary is the gate's first JSON object line; the
gate hash and stdout hash bind the executed tool and its printed receipt.
The gate is not run when the container or tree check has already failed.
Any output files (`--seal-out`, `--extract-flare-manifest`,
`--preparation-out`) are written only after the external gate passes.

Exit status `1` with a summary whose `ok` is `false` is a package finding.
Any other non-clean result - a missing script, timeout, non-0/1 exit status,
missing or non-JSON summary, or an exit status and summary `ok` that disagree
- fails closed as an invalid external gate. The external gate has a
300-second timeout. Run the gate directly or pass `--struct-mode` through
your own wrapper for diagnostic struct scanning beyond its default
`cublas` mode. This attestation does not replace Ember's boot verification
of graph bindings or signatures.

## Usage and result

```sh
python3 scripts/deepseek41_export_package_gate.py model.safetensors
python3 scripts/deepseek41_export_package_gate.py model.safetensors \
  --expected-flare-manifest-sha256 <64-hex> \
  --seal-out package.seal.json
python3 scripts/deepseek41_export_package_gate.py model.safetensors \
  --expected-seal package.seal.json
python3 scripts/deepseek41_export_package_gate.py model.safetensors \
  --extract-flare-manifest flare.manifest.bin
python3 scripts/deepseek41_export_package_gate.py model.safetensors \
  --unmapped-args-gate /path/to/ember/tools/export-kit/unmapped_args_gate.py
```

The command prints a deterministic JSON report with `ok`, `package`, `issues`,
`seal`, and `seal_matches_expected`. The seal binds file/header/data byte
counts, header SHA-256, tensor/align counts, covered/unaccounted payload bytes,
metadata format, both metadata tensor SHA-256 digests and the manifest
offset and byte count. Extraction writes the exact bytes used for the
digest, only after the requested comparisons pass. A seal does not bind
weight contents. Use Ember's publisher and content verification before serving.
`--seal-out`, `--extract-flare-manifest`, and `--expected-seal` use exclusive
writes/read-only inputs; they never overwrite an existing file.

Exit codes: `0` package accepted, `1` package issues found (including digest or
seal mismatch or an external gate reporting findings), `2` invalid input,
unreadable/unwritable path, or an unusable external gate result.

## Scope

The gate decodes the version 2 `flare.locations` table and requires at
least one location. It checks unique 32-byte IDs, deployment hints,
companion path components and tensor names against Ember's
`payload2/parse.rs`. Primary names must exist in the same header.
`locations.primary` and `locations.external` count entries, not shards.
Unknown tags and repeated singular fields fail this export check.
With `--check-companions`, each location must resolve to a nonempty
tensor. The gate opens each distinct companion path under the primary
directory without following symlink components. It checks regular files,
tensor geometry and gap-free coverage from headers only. `companion_files`
counts distinct paths and `companion_file_bytes` sums file sizes, not bytes
read or hashed. The primary seal does not bind companion contents.

Manifest projection is optional. The gate does not verify signatures,
compare CSF capacities, check payload slices or prove GPU serving. Gap-free
coverage is an acceptance-gate policy stricter than Ember's seek-by-offset
loader, which can read a tensor even when unrelated payload bytes are
unaccounted for.

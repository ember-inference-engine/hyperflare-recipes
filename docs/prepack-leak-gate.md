# Pre-pack VMM allocation leak gate

`scripts/deepseek41_prepack_leak_gate.py` audits a DeepSeek V4.1 export-plan
allocation report before the package is packed. It rejects device VMM
allocations that occupy VRAM or package bytes without being referenced by any
captured graph. The audit is offline and uses only the Python standard library;
it does not import torch, b12x, ignition, or Ember.

## Audited contract

The input is a plain or gzip-compressed JSON object with an `allocations`
list, or `-` for standard input. The script snapshots file inputs from a bounded
non-blocking regular file (128 MiB compressed and decompressed limits, also
enforced on `-` stdin), rejects FIFOs, directories, devices, non-finite JSON
constants, and duplicate fields, and verifies the opened file and path identity
before and after reading so a swapped or replaced report cannot be audited
silently. Stable symlinks to regular files remain accepted. An allocation
entry carries:

- `name` (required): allocation identifier such as `device-37`.
- `size` or `size_bytes` (required): mapped byte size.
- `stored` or `stored_bytes` (required): payload bytes written into the
  allocation. Use `0` for an allocation with no stored payload.
- `storage`: optional semantic storage label such as
  `scratch.attention_logits_overlay.float32`.
- `memory`: optional `Device`, `MappedHost`, or `Peer` (case-insensitive,
  hyphens accepted); omitted legacy entries are device allocations unless the
  name starts with `host-` or `peer-`.
- `graph_refs` or `graph_references`: a nonnegative integer reference count or
  a list of distinct graph names. A top-level `graph_refs` object mapping
  allocation names to the same forms, or a `referenced_allocations` list of
  allocation names, supplies references when the entry omits them.

The allocation list must be nonempty. Reference maps supply explicit counts;
an absent key is not a zero. The optional `referenced_allocations` list
instead declares the complete set of referenced names, so `[]` means none.
All reference sources must agree, and every listed name must exist.

Missing reference information, duplicate allocation names, conflicting
reference counts, negative or non-integer sizes, and stored bytes larger than
the mapped size are invalid input. The gate fails closed on invalid input
rather than assuming an omitted reference count is zero.

For every device allocation with `graph_refs == 0`:

- when `stored_bytes > max_unreferenced_stored_bytes` (default `4 MiB`, strict
  greater-than), report an unreferenced stored-payload leak;
- when `stored_bytes == 0` and `size_bytes > max_unreferenced_pure_scratch_bytes`
  (default `16 MiB`, strict greater-than), report an unreferenced pure-scratch
  leak.

Host mappings (`MappedHost`/`mapped_host`, `host`, or `host-*` legacy names) and peer mappings are outside the device VMM gate.

## Usage and result

```sh
python3 scripts/deepseek41_prepack_leak_gate.py export-plan.json
python3 scripts/deepseek41_prepack_leak_gate.py export-plan.json.gz \
  --max-unreferenced-stored-bytes 4194304 \
  --max-unreferenced-pure-scratch-bytes 16777216
```

The command prints a JSON report with `ok`, `thresholds`,
`allocations_checked`, `device_allocations`, `unreferenced_device_bytes`, and
`violations`. Each violation names the allocation, storage label, mapped and
stored bytes, graph reference count, and reason. The command exits `0` when no
violation exists, `1` when a violation is found, and `2` for invalid or
incomplete input.

The recipes repository does not create the export-plan allocation table; the
exporter that builds the package supplies each allocation's mapped size, stored
bytes, and graph reference count. The gate must run against that pre-pack
report before payload serialization so an unreferenced mapping cannot be
written into a multi-hundred-gigabyte package. A recipe-side source audit
cannot substitute for this input because `Unknown storage` classification and
graph reachability exist only in the export planner.

The audit checks allocation reachability only. It does not prove numerical
parity, serving behavior on GPU, or that every referenced allocation is used
by every graph.

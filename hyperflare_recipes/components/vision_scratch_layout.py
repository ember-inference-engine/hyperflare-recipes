# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Element layout of the aliased DeepSeek vision encoder scratch slab.

`PreparedVision` executes its patch projection, 32 transformer blocks, final
normalization, and aligner strictly in that order on one stream.  The
declaration tensors therefore fall into lifetime groups rather than requiring
one backing allocation per field:

- `residual` stays live from the patch projection through the final
  normalization and owns a dedicated region.
- `normalized`, `attended`, and the MLP output share one region: the MLP writes
  its output after the second normalization consumes `normalized`, and the next
  block's first normalization overwrites `normalized` after the residual add
  consumes the MLP output.
- `patches` (projection input shape), `qkv` (attention input), `projected`
  (attention output projection), `query`/`key`/`value` (attention shape
  declarations), `intermediate` (MLP activation), and the aligner tensors occupy
  one capacity-enough region whose spans do not overlap any tensor live at the
  same sequence point: `qkv` is written before attention reads it, `projected`
  is written after attention finishes, `intermediate` is written after `qkv` is
  dead, and the aligner runs after every block has finished.
- `mlp.gate_up` is the only other dedicated region because it is written while
  both `residual` and `normalized` are live.

The aligner tensors stay disjoint from each other (`merged`, `aligned`,
`activated`, `output`), so the initial preparation and benchmark fixtures that
bind `align1`/`align2` inputs and outputs never self-alias.

Every operator constructed by `PreparedVision` has pairwise disjoint
simultaneous declaration operands: projection and normalization source/output
pairs, `SwiGLU` gate/up, intermediate, and output stages, aligner inputs and
outputs, and the varlen-attention `query`/`key`/`value` declarations against
`attended`.  b12x executes each tuning candidate's producer and invocation in
stream order, so those disjoint operator operand sets are never read and written
by concurrent tuning streams.  `VisionScratch.rows()` slices prefix rows from
the maximum-capacity slab and retains these offsets; prefix slices of disjoint
spans remain disjoint.

The constants below match the shared DeepSeek V4 and DeepSeek V4.1 vision
geometries (`width=1024`, `16` heads of width `64`, MLP intermediate `2816`,
`588` patch columns, and `9` patches per merged feature).  Both recipes cover
the `576`, `1152`, and `2304` patch capacities; DeepSeek V4 adds `3456` at
hidden size `4096` and DeepSeek V4.1 adds `4608` and `9216` at hidden sizes
`4096` and `5120`.

All offsets and sizes are in BF16 elements.  The module is pure stdlib so the
layout and its byte savings can be tested without torch.
"""

from __future__ import annotations

from dataclasses import dataclass


_VISION_WIDTH = 1024
_VISION_HEADS = 16
_VISION_HEAD_DIM = 64
_VISION_MLP_INTERMEDIATE = 2816
_PATCH_COLUMNS = 588
_MERGE_COLUMNS = 9216


@dataclass(frozen=True)
class VisionScratchPlacement:
    offset: int
    shape: tuple[int, ...]

    @property
    def numel(self) -> int:
        result = 1
        for extent in self.shape:
            result *= extent
        return result


@dataclass(frozen=True)
class VisionScratchLayout:
    """Placements and total BF16 element count of one vision scratch slab."""

    patches: int
    hidden: int
    total_elements: int
    placements: dict[str, VisionScratchPlacement]

    @property
    def total_bytes(self) -> int:
        return self.total_elements * 2

    @property
    def unaliased_elements(self) -> int:
        return sum(placement.numel for placement in self.placements.values())

    @property
    def unaliased_bytes(self) -> int:
        return self.unaliased_elements * 2

    @property
    def saved_bytes(self) -> int:
        return self.unaliased_bytes - self.total_bytes

    def placement(self, name: str) -> VisionScratchPlacement:
        return self.placements[name]


def vision_scratch_layout(patches: int, hidden: int) -> VisionScratchLayout:
    """Return the single-slab BF16 element layout for a vision encoder capacity."""
    if isinstance(patches, bool) or not isinstance(patches, int) or patches <= 0:
        raise ValueError(f"vision scratch patches must be a positive integer, got {patches!r}")
    if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden <= 0:
        raise ValueError(f"vision scratch hidden must be a positive integer, got {hidden!r}")
    merged_rows = patches // 9
    width = patches * _VISION_WIDTH
    residual = VisionScratchPlacement(0, (patches, _VISION_WIDTH))
    normalized_offset = width
    qkv_offset = 2 * width
    align_offsets = merged_rows * _MERGE_COLUMNS
    align_span = align_offsets + 3 * merged_rows * hidden
    qkv_span = max(
        patches * (3 * _VISION_WIDTH),
        patches * _PATCH_COLUMNS,
        patches * _VISION_MLP_INTERMEDIATE,
        align_span,
    )
    gate_up_offset = qkv_offset + qkv_span
    placements = {
        "patches": VisionScratchPlacement(qkv_offset, (patches, _PATCH_COLUMNS)),
        "residual": residual,
        "normalized": VisionScratchPlacement(normalized_offset, (patches, _VISION_WIDTH)),
        "qkv": VisionScratchPlacement(qkv_offset, (patches, 3 * _VISION_WIDTH)),
        "query": VisionScratchPlacement(qkv_offset, (patches, _VISION_HEADS, _VISION_HEAD_DIM)),
        "key": VisionScratchPlacement(
            qkv_offset + width, (patches, _VISION_HEADS, _VISION_HEAD_DIM)
        ),
        "value": VisionScratchPlacement(
            qkv_offset + 2 * width, (patches, _VISION_HEADS, _VISION_HEAD_DIM)
        ),
        "attended": VisionScratchPlacement(normalized_offset, (patches, _VISION_WIDTH)),
        "projected": VisionScratchPlacement(qkv_offset, (patches, _VISION_WIDTH)),
        "mlp_gate_up": VisionScratchPlacement(
            gate_up_offset, (patches, 2 * _VISION_MLP_INTERMEDIATE)
        ),
        "mlp_intermediate": VisionScratchPlacement(
            qkv_offset, (patches, _VISION_MLP_INTERMEDIATE)
        ),
        "mlp_output": VisionScratchPlacement(normalized_offset, (patches, _VISION_WIDTH)),
        "merged": VisionScratchPlacement(qkv_offset, (merged_rows, _MERGE_COLUMNS)),
        "aligned": VisionScratchPlacement(
            qkv_offset + align_offsets, (merged_rows, hidden)
        ),
        "activated": VisionScratchPlacement(
            qkv_offset + align_offsets + merged_rows * hidden, (merged_rows, hidden)
        ),
        "output": VisionScratchPlacement(
            qkv_offset + align_offsets + 2 * merged_rows * hidden, (merged_rows, hidden)
        ),
    }
    total_elements = gate_up_offset + patches * (2 * _VISION_MLP_INTERMEDIATE)
    layout = VisionScratchLayout(
        patches=patches,
        hidden=hidden,
        total_elements=total_elements,
        placements=placements,
    )
    for name, placement in placements.items():
        if placement.offset < 0 or placement.offset + placement.numel > total_elements:
            raise AssertionError(f"vision scratch placement {name} exceeds the shared slab")
    return layout

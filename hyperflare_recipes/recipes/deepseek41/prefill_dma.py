# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Torch-free DeepSeek V4.1 prefill PCIe DMA wire-codec mapping.

The b12x ``DmaAllReduce`` constructor accepts an explicit ``fp8`` wire mode that
overrides its process environment variable. ``bf16`` maps to the explicit empty
mode so a DeepSeek core never inherits an ambient transport switch; callers that
leave the runtime helper's ``wire_codec`` as ``None`` retain b12x's process
default. Compressed modes map to native b12x DMA codecs:
- ``mxfp8`` -> ``mx_ring`` (both ring phases compressed, 132 B per 128 BF16)
- ``mxfp8-ag`` -> ``mx`` (allgather-only MXFP8 compression, single rounding)
- ``mxfp8-a2a`` -> ``mx_a2a`` (quantize-once MXFP8 all-to-all)
- ``mxfp8-2x2`` -> ``mx_2x2`` (four-rank 2x2 MXFP8 half-exchange all-reduce)
- ``mxfp4-a2a`` -> ``mx4_a2a`` (four-rank block-32 MXFP4 all-to-all all-reduce)
"""

PREFILL_DMA_CODECS: tuple[str, ...] = (
    "bf16",
    "mxfp8",
    "mxfp8-ag",
    "mxfp8-a2a",
    "mxfp8-2x2",
    "mxfp4-a2a",
)
PREFILL_DMA_WIRE_MODES: dict[str, str] = {
    "bf16": "",
    "mxfp8": "mx_ring",
    "mxfp8-ag": "mx",
    "mxfp8-a2a": "mx_a2a",
    "mxfp8-2x2": "mx_2x2",
    "mxfp4-a2a": "mx4_a2a",
}


def validate_prefill_dma_codec(codec: str) -> str:
    """Return ``codec`` when it is a supported recipe-level prefill DMA codec."""
    if codec not in PREFILL_DMA_WIRE_MODES:
        raise ValueError(
            f"prefill_dma_codec must be one of {', '.join(PREFILL_DMA_CODECS)}, got {codec!r}"
        )
    return codec


def prefill_dma_wire_mode(codec: str) -> str:
    """Map a recipe codec name to the explicit b12x ``DmaAllReduce(fp8=...)`` mode."""
    validate_prefill_dma_codec(codec)
    return PREFILL_DMA_WIRE_MODES[codec]


def prefill_dma_compressed(codec: str) -> bool:
    """Return whether ``codec`` compresses the DMA wire payload."""
    validate_prefill_dma_codec(codec)
    return codec != "bf16"

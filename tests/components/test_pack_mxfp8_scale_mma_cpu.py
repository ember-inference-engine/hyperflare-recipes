# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU oracle & AST contract tests for fused pack_mxfp8_scale_mma."""

from __future__ import annotations

import ast
import random
import struct
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MHC_OVERLAP_PY = REPO_ROOT / "hyperflare_recipes" / "components" / "mhc_overlap.py"


def _reference_pack_mxfp8_scale_mma(scale_rows: list[list[int]], hidden: int) -> bytes:
    """Exact pure-Python equivalent of the base ATen pad + view + permute + contiguous."""
    assert hidden % 128 == 0
    rows = len(scale_rows)
    cols = hidden // 32
    for row in scale_rows:
        assert len(row) == cols
    padded_rows = ((rows + 127) // 128) * 128
    m_tiles = padded_rows // 128
    k_tiles = hidden // 128
    padded = [list(r) for r in scale_rows] + [[127] * cols for _ in range(padded_rows - rows)]
    out = bytearray(m_tiles * k_tiles * 32 * 4 * 4)
    pos = 0
    for m in range(m_tiles):
        for k in range(k_tiles):
            for r32 in range(32):
                for q in range(4):
                    src_row = m * 128 + q * 32 + r32
                    for b in range(4):
                        out[pos] = padded[src_row][k * 4 + b]
                        pos += 1
    return bytes(out)


def _kernel_model_pack_mxfp8_scale_mma(
    flat_buf: bytes,
    src_offset: int,
    rows: int,
    src_row_stride: int,
    hidden: int,
) -> tuple[bytes, bool, int]:
    """Exact model of _pack_mxfp8_scale_mma_kernel including alignment branch & K_BLOCK."""
    assert hidden % 128 == 0 and hidden > 0
    padded_rows = ((rows + 127) // 128) * 128
    m_tiles = padded_rows // 128
    k_tiles = hidden // 128
    k_block = 4 if (m_tiles > 4 and k_tiles % 4 == 0) else 1
    out_words = [0] * (m_tiles * k_tiles * 128)
    src_misaligned = ((src_offset & 3) != 0) or (rows > 1 and (src_row_stride & 3) != 0)

    for m_tile in range(m_tiles):
        for kt_blk in range(k_tiles // k_block):
            kt_base = kt_blk * k_block
            out_tile_base = (m_tile * k_tiles + kt_base) * 128
            for dk in range(k_block):
                kt = kt_base + dk
                for w in range(128):
                    r_local = ((w & 3) << 5) | (w >> 2)
                    row = m_tile * 128 + r_local
                    in_row = row < rows
                    out_off = out_tile_base + dk * 128 + w
                    if src_misaligned:
                        if in_row:
                            base = src_offset + row * src_row_stride + kt * 4
                            b0 = flat_buf[base + 0]
                            b1 = flat_buf[base + 1]
                            b2 = flat_buf[base + 2]
                            b3 = flat_buf[base + 3]
                        else:
                            b0 = b1 = b2 = b3 = 127
                        val = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                    else:
                        if in_row:
                            word_addr = src_offset + ((row * (src_row_stride >> 2) + kt) << 2)
                            assert (word_addr & 3) == 0, f"unaligned 32-bit load at {word_addr}"
                            val = struct.unpack_from("<I", flat_buf, word_addr)[0]
                        else:
                            val = 0x7F7F7F7F
                    out_words[out_off] = val

    out_bytes = b"".join(struct.pack("<I", w & 0xFFFFFFFF) for w in out_words)
    return out_bytes, src_misaligned, k_block


class TestPackMxfp8ScaleMmaCpu(unittest.TestCase):
    def test_row_bijection_and_boundary_rows_31_32_127_128(self):
        # Distinct byte values encoding (row, col) to catch any swapped row-mode indices.
        hidden = 384  # k_tiles = 3, cols = 12
        rows = 130  # spans row 31, 32, 127, 128, 129 + tail padding 130..255
        cols = hidden // 32
        mat = [[((r * 37 + c * 13 + 5) & 0xFF) for c in range(cols)] for r in range(rows)]
        # Make boundary rows 31, 32, 127, 128 uniquely identifiable across every col.
        for marker_row, base_val in ((31, 0xA0), (32, 0xB0), (127, 0xC0), (128, 0xD0)):
            mat[marker_row] = [(base_val + c) & 0xFF for c in range(cols)]
        flat = bytes(b for r in mat for b in r)

        ref = _reference_pack_mxfp8_scale_mma(mat, hidden)
        got, misaligned, k_block = _kernel_model_pack_mxfp8_scale_mma(flat, 0, rows, cols, hidden)
        self.assertFalse(misaligned)
        self.assertEqual(k_block, 1)
        self.assertEqual(got, ref)

        # Explicitly verify padded rows 130..255 are all 127 (0x7F).
        m_tiles, k_tiles = 2, 3
        for m in range(m_tiles):
            for k in range(k_tiles):
                for r32 in range(32):
                    for q in range(4):
                        src_row = m * 128 + q * 32 + r32
                        off = ((((m * k_tiles + k) * 32 + r32) * 4 + q) * 4)
                        chunk = list(got[off : off + 4])
                        if src_row < rows:
                            self.assertEqual(chunk, mat[src_row][k * 4 : k * 4 + 4])
                        else:
                            self.assertEqual(chunk, [127, 127, 127, 127])

    def test_randomized_aligned_unaligned_and_strided_cases(self):
        rng = random.Random(20261223)
        cases = [
            # (rows, hidden, src_offset, extra_row_pad, expect_misaligned, expect_k_block)
            (1, 128, 0, 0, False, 1),
            (1, 5120, 0, 999, False, 1),      # M=1 arbitrary odd stride(0), aligned base
            (1, 5120, 1, 999, True, 1),       # M=1 arbitrary odd stride(0), byte-offset 1
            (6, 5120, 0, 0, False, 1),        # decode/verify DSV4.1
            (12, 5120, 1, 0, True, 1),        # contiguous byte-offset 1 slice
            (32, 5120, 2, 0, True, 1),        # contiguous byte-offset 2 slice
            (33, 384, 3, 0, True, 1),         # contiguous byte-offset 3 slice, non-mult-4 k_tiles
            (127, 256, 0, 0, False, 1),
            (128, 256, 0, 0, False, 1),
            (129, 256, 0, 1, True, 1),        # M>1 odd row_stride
            (129, 256, 0, 4, False, 1),       # M>1 4B-aligned row-padded stride
            (641, 512, 0, 0, False, 4),       # m_tiles=6 > 4, k_tiles=4 -> K_BLOCK=4 aligned
            (641, 512, 1, 0, True, 4),        # m_tiles=6 > 4, k_tiles=4 -> K_BLOCK=4 unaligned
            (641, 384, 0, 0, False, 1),       # m_tiles=6 > 4, k_tiles=3 % 4 != 0 -> K_BLOCK=1
        ]
        for rows, hidden, src_offset, extra_pad, expect_misaligned, expect_k_block in cases:
            cols = hidden // 32
            stride = cols + extra_pad
            mat = [[rng.randrange(0, 256) for _ in range(cols)] for _ in range(rows)]
            buf = bytearray(src_offset + rows * stride + 16)
            for idx in range(len(buf)):
                buf[idx] = 0xEE  # poison sentinel outside active slice
            for r in range(rows):
                start = src_offset + r * stride
                buf[start : start + cols] = bytes(mat[r])
            ref = _reference_pack_mxfp8_scale_mma(mat, hidden)
            got, misaligned, k_block = _kernel_model_pack_mxfp8_scale_mma(
                bytes(buf), src_offset, rows, stride, hidden
            )
            self.assertEqual(misaligned, expect_misaligned, f"case {(rows, hidden, src_offset, extra_pad)}")
            self.assertEqual(k_block, expect_k_block, f"case {(rows, hidden, src_offset, extra_pad)}")
            self.assertEqual(got, ref, f"mismatch on case {(rows, hidden, src_offset, extra_pad)}")

    def test_ast_and_pdl_contracts(self):
        src = MHC_OVERLAP_PY.read_text(encoding="utf-8")
        tree = ast.parse(src)

        funcs = {
            node.name: node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
        }
        self.assertIn("_pack_mxfp8_scale_mma_kernel", funcs)
        self.assertIn("pack_mxfp8_scale_mma", funcs)
        self.assertIn("_supports_pdl", funcs)

        knode = funcs["_pack_mxfp8_scale_mma_kernel"]
        # USE_PDL must default to False.
        arg_names = [a.arg for a in knode.args.args]
        defaults = dict(zip(arg_names[-len(knode.args.defaults):], knode.args.defaults))
        self.assertIn("USE_PDL", defaults)
        self.assertIsInstance(defaults["USE_PDL"], ast.Constant)
        self.assertIs(defaults["USE_PDL"].value, False)

        # Must disable compile-time alignment specialization on Src.
        deco_src = "\n".join(ast.get_source_segment(src, d) or "" for d in knode.decorator_list)
        self.assertIn("do_not_specialize_on_alignment", deco_src)
        self.assertIn('"Src"', deco_src)

        # Must issue PDL wait at entry and launch_dependents at exit.
        ksrc = ast.get_source_segment(src, knode) or ""
        self.assertIn("tl.extra.cuda.gdc_wait()", ksrc)
        self.assertIn("tl.extra.cuda.gdc_launch_dependents()", ksrc)
        self.assertLess(
            ksrc.index("tl.extra.cuda.gdc_wait()"),
            ksrc.index("tl.extra.cuda.gdc_launch_dependents()"),
        )
        self.assertIn("tl.cast(Src, tl.uint64)", ksrc)

        # Wrapper must gate on torch.uint8, rows > 0, k_tiles > 0, stride(1) == 1, wrap_triton, launch_pdl.
        wsrc = ast.get_source_segment(src, funcs["pack_mxfp8_scale_mma"]) or ""
        self.assertIn("scale_rows.dtype is torch.uint8", wsrc)
        self.assertIn("scale_rows.stride(1) == 1", wsrc)
        self.assertIn("rows > 0", wsrc)
        self.assertIn("k_tiles > 0", wsrc)
        self.assertIn("torch.library.wrap_triton(_pack_mxfp8_scale_mma_kernel)", wsrc)
        self.assertIn("launch_pdl=use_pdl", wsrc)
        # Zero new env flags introduced.
        self.assertNotIn("os.environ", wsrc)
        self.assertNotIn("os.getenv", wsrc)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib verification for direct per-layer verify window staging on small batches."""

import ast
import pathlib
import types
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"


def _load_decoder_items(*names: str, extra_globals: dict | None = None) -> dict:
    tree = ast.parse(DECODER_PATH.read_text(encoding="utf-8"), filename=str(DECODER_PATH))
    selected = []
    wanted = set(names)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in wanted:
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted:
            selected.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "PreparedDecoder" and "PreparedDecoder.__call__" in wanted:
            call_node = next(
                m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == "__call__"
            )
            selected.append(call_node)
    ns = dict(extra_globals or {})
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(DECODER_PATH), "exec"), ns)
    return ns


class _FakeByteTensor:
    """Minimal byte-plane stand-in tracking copy_() calls and slices."""

    def __init__(self, shape: tuple[int, ...], *, data: bytearray | None = None, offset: int = 0, copy_log: list):
        self.shape = tuple(shape)
        self.offset = offset
        self.copy_log = copy_log
        size = 1
        for dim in self.shape:
            size *= dim
        self._size = size
        self.data = bytearray(size) if data is None else data

    def __getitem__(self, item):
        if isinstance(item, int):
            stride = self._size // self.shape[0]
            return _FakeByteTensor(
                self.shape[1:], data=self.data, offset=self.offset + item * stride, copy_log=self.copy_log
            )
        if isinstance(item, tuple) and len(item) == 2 and item[0] == slice(None) and isinstance(item[1], slice):
            rows, cols = self.shape
            start = 0 if item[1].start is None else item[1].start
            stop = cols if item[1].stop is None else item[1].stop
            width = stop - start
            out = bytearray(rows * width)
            for r in range(rows):
                src_base = self.offset + r * cols + start
                out[r * width : (r + 1) * width] = self.data[src_base : src_base + width]
            return _FakeByteTensor((rows, width), data=out, offset=0, copy_log=self.copy_log)
        raise TypeError(f"unsupported index: {item!r}")

    def copy_(self, src: "_FakeByteTensor"):
        self.copy_log.append((self.shape, src.shape))
        self.data[self.offset : self.offset + self._size] = src.data[src.offset : src.offset + src._size]
        return self

    def slice_bytes(self) -> bytes:
        return bytes(self.data[self.offset : self.offset + self._size])


class _FakeActTensor:
    def __init__(self, shape: tuple[int, ...], device: str = "cuda"):
        self.shape = tuple(shape)
        self.device = device

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def __getitem__(self, item):
        del item
        return self

    def expand(self, *shape):
        return _FakeActTensor((self.shape[0], 4, self.shape[-1]), self.device)

    def contiguous(self):
        return self

    def fill_(self, value):
        del value
        return self


class TestSmallBatchDirectVerifyStagingStatic(unittest.TestCase):
    def test_compact_verify_staging_threshold_boundaries(self):
        ns = _load_decoder_items(
            "_COMPACT_VERIFY_STAGING_MIN_SAVINGS_BYTES",
            "_should_use_compact_verify_staging",
        )
        threshold = ns["_COMPACT_VERIFY_STAGING_MIN_SAVINGS_BYTES"]
        should_compact = ns["_should_use_compact_verify_staging"]

        self.assertEqual(threshold, 12 << 20)
        # C=1..C=4 (40 layers * batch * 128 * 528 = 2.58..10.31 MiB <= 12 MiB) use direct staging.
        for batch in (1, 2, 3, 4):
            self.assertFalse(
                should_compact(num_layers=40, batch=batch, max_query_tokens=6),
                f"expected direct staging for batch={batch}",
            )
            self.assertFalse(
                should_compact(num_layers=40, batch=batch, max_query_tokens=16),
                f"expected direct staging for batch={batch}, width=16",
            )
        # batch >= 5 (>= 12.89 MiB > 12 MiB), including C=32..C=1024 wide graphs, stays compact.
        for batch in (5, 8, 16, 32, 64, 128, 256):
            self.assertTrue(
                should_compact(num_layers=40, batch=batch, max_query_tokens=6),
                f"expected compact staging for batch={batch}",
            )
            self.assertTrue(
                should_compact(num_layers=40, batch=batch, max_query_tokens=128),
                f"expected compact staging for batch={batch}, max_query_tokens=128",
            )
        # Queries longer than the 128-token ring window always stay direct.
        for batch in (1, 8, 64):
            self.assertFalse(should_compact(num_layers=40, batch=batch, max_query_tokens=129))
        # Degenerate zero counts fail closed to False.
        self.assertFalse(should_compact(num_layers=0, batch=8, max_query_tokens=6))
        self.assertFalse(should_compact(num_layers=40, batch=0, max_query_tokens=6))

    def test_prepared_decoder_init_wires_helper(self):
        src = DECODER_PATH.read_text(encoding="utf-8")
        self.assertIn("self._compact_verify_staging = _should_use_compact_verify_staging(", src)
        self.assertIn("num_layers=len(weights.layers),", src)
        self.assertIn("batch=metadata.state_rows.numel(),", src)
        self.assertIn("max_query_tokens=metadata.max_query_tokens,", src)

    def test_direct_staging_eliminates_all_per_layer_copies_and_preserves_commit_bytes(self):
        copy_log: list = []

        class _FakeTorch:
            uint8 = "uint8"
            int32 = "int32"
            float32 = "float32"
            Tensor = _FakeActTensor

            @staticmethod
            def empty(shape, *, dtype=None, device=None):
                if dtype == "uint8":
                    return _FakeByteTensor(shape, copy_log=copy_log)
                return _FakeActTensor(shape, device=device or "cuda")

            @staticmethod
            def zeros(shape, *, dtype=None, device=None):
                return _FakeActTensor(shape, device=device or "cuda")

            @staticmethod
            def full(shape, fill_value, *, dtype=None, device=None):
                del fill_value
                return _FakeActTensor(shape, device=device or "cuda")

        ns = _load_decoder_items(
            "PreparedDecoder.__call__",
            extra_globals={
                "torch": _FakeTorch,
                "_normalized_head": lambda residual, mix, weight, eps, sample_indices=None: _FakeActTensor((residual.shape[0], 5120)),
                "_engram_consumer_inputs": lambda *a, **kw: (None, None),
                "_mean_four_streams_bf16": lambda x: x,
                "init_mhc_streams": lambda emb, row_indices=None: (
                    _FakeActTensor((emb.shape[0], 4, emb.shape[1])),
                    _FakeActTensor((emb.shape[0], 4)),
                ),
            },
        )
        run_call = ns["__call__"]

        num_layers = 4
        batch = 1
        max_q = 6
        window = 128
        record = 528

        def _execute(*, compact: bool):
            copy_log.clear()
            layer_caches = []

            class _FakeLayer:
                boundary = None
                has_image_mask = False

                def __init__(self, idx: int):
                    self.idx = idx

                def __call__(self, incoming, pre_mix, metadata, indices, selection, **kw):
                    wc = kw["window_cache"]
                    layer_caches.append(wc)
                    # Simulate SnapshotAndCache writing history [0..127] and suffix [128..133].
                    suffix_offset = window * record
                    for q in range(max_q):
                        byte_val = (self.idx * 17 + q + 1) & 0xFF
                        start = wc.offset + suffix_offset + q * record
                        wc.data[start : start + record] = bytes([byte_val]) * record
                    return incoming, pre_mix, (wc, self.idx), selection

            dec = types.SimpleNamespace(
                encoder_only=False,
                dfly2_indices=False,
                aux_layers=(),
                auxiliary_shape=(1, 1),
                auxiliary_dtype="bf16",
                index_capture_layers=(),
                engram_consumers={},
                engram_overlaps={},
                ffn_engram_overlaps={},
                engram_projects={},
                staging_shape=(num_layers, batch, (max_q if compact else window + max_q) * record),
                layer_staging_shape=(batch, (window + max_q) * record) if compact else None,
                compact_head=False,
                compact_logits=False,
                scoring=None,
                vision=None,
                mode="verify",
                safe_tokens=_FakeActTensor((max_q,)),
                embedding=lambda *, token_ids, num_rows: _FakeActTensor((max_q, 5120)),
                window_metadata=lambda m: None,
                table_requests=type(
                    "_FakeTableRequests",
                    (),
                    {
                        "__call__": lambda self, m: None,
                        "commit": lambda self, *a, **kw: None,
                    },
                )(),
                weights=types.SimpleNamespace(
                    config=types.SimpleNamespace(decoder_start=None, text={"rms_norm_eps": 1e-6}),
                    norm=_FakeActTensor((5120,)),
                ),
                layers=tuple(_FakeLayer(i) for i in range(num_layers)),
                head=lambda h, **kw: _FakeActTensor((h.shape[0], 129280)),
                project_deferred_head=lambda h, m: (h, _FakeActTensor((h.shape[0], 129280))),
            )
            meta = types.SimpleNamespace(
                token_ids=dec.safe_tokens,
                live_counts=_FakeActTensor((2,)),
                sample_indices=_FakeActTensor((max_q,)),
                lengths=_FakeActTensor((batch,)),
            )
            _, _, _, (staging, _, _) = run_call(dec, meta)
            staged_offset = 0 if compact else window
            committed_per_layer = [
                staging[i].slice_bytes()[staged_offset * record : (staged_offset + max_q) * record]
                for i in range(num_layers)
            ]
            return list(copy_log), committed_per_layer, layer_caches

        compact_copies, compact_bytes, compact_caches = _execute(compact=True)
        direct_copies, direct_bytes, direct_caches = _execute(compact=False)

        self.assertEqual(len(compact_copies), num_layers)
        self.assertEqual(direct_copies, [])
        self.assertEqual(direct_bytes, compact_bytes)
        # Direct staging passes distinct per-layer planes rather than reusing one shared layer buffer.
        self.assertEqual(len({c.offset for c in direct_caches}), num_layers)
        self.assertEqual(len({c.offset for c in compact_caches}), 1)


if __name__ == "__main__":
    unittest.main()

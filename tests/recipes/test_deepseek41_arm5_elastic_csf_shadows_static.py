# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU contract tests for Arm 5 elastic + live CSF shadow ABI, accounting, and tools."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_module_direct(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_shadow_modules():
    """Load shadow_csf, config, and shadow_accounting without importing torch or ignition."""
    saved = {
        key: value
        for key, value in sys.modules.items()
        if key == "hyperflare_recipes" or key.startswith("hyperflare_recipes.")
    }

    pkg_root = types.ModuleType("hyperflare_recipes")
    pkg_root.__path__ = [str(REPO_ROOT / "hyperflare_recipes")]
    pkg_comp = types.ModuleType("hyperflare_recipes.components")
    pkg_comp.__path__ = [str(REPO_ROOT / "hyperflare_recipes/components")]
    pkg_rec = types.ModuleType("hyperflare_recipes.recipes")
    pkg_rec.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes")]
    pkg_ds41 = types.ModuleType("hyperflare_recipes.recipes.deepseek41")
    pkg_ds41.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes/deepseek41")]
    fake_params = types.ModuleType("hyperflare_recipes.parameters")
    fake_params.mxfp8_packed_bytes = lambda r, c: r * c + 2 * (r * c // 32)

    sys.modules["hyperflare_recipes"] = pkg_root
    sys.modules["hyperflare_recipes.parameters"] = fake_params
    sys.modules["hyperflare_recipes.components"] = pkg_comp
    sys.modules["hyperflare_recipes.recipes"] = pkg_rec
    sys.modules["hyperflare_recipes.recipes.deepseek41"] = pkg_ds41

    try:
        shadow_csf = _load_module_direct(
            "hyperflare_recipes.components.shadow_csf",
            "hyperflare_recipes/components/shadow_csf.py",
        )
        config = _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.config",
            "hyperflare_recipes/recipes/deepseek41/config.py",
        )
        accounting = _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.shadow_accounting",
            "hyperflare_recipes/recipes/deepseek41/shadow_accounting.py",
        )
        return shadow_csf, config, accounting
    finally:
        for key in list(sys.modules):
            if key == "hyperflare_recipes" or key.startswith("hyperflare_recipes."):
                sys.modules.pop(key, None)
        sys.modules.update(saved)


def _build_packed_csf_bytes(layout, seg_records: list[list[tuple[int, int]]]) -> bytearray:
    """Construct a valid unpadded packed compact CSF uint8 buffer matching b12x BlockStorageLayout."""
    assert len(seg_records) == layout.storage_experts
    total_records = sum(len(r) for r in seg_records)
    values_offset = layout.source_records + 2 * total_records
    total_bytes = ((values_offset + total_records + 15) // 16) * 16
    buf = bytearray(total_bytes)
    struct.pack_into("<q", buf, 0, values_offset)
    cursor = 0
    for s, recs in enumerate(seg_records):
        # Fill bases & codes with deterministic segment-identifying patterns.
        b_off = layout.bases_offset + s * layout.rows
        buf[b_off : b_off + layout.rows] = bytes([(s * 17 + i) & 0xFF for i in range(layout.rows)])
        c_off = layout.codes_offset + s * layout.code_bytes
        buf[c_off : c_off + 16] = bytes([(s * 31 + i) & 0xFF for i in range(16)])
        # Page bases: page 0 starts at cursor, remaining pages advance across recs.
        pb_vals = [cursor] * layout.pages
        if layout.pages > 1 and len(recs) >= 2:
            pb_vals[-1] = cursor + len(recs) - 1
            last_off = 1
        else:
            last_off = len(recs)
        struct.pack_into(f"<{layout.pages}I", buf, layout.page_bases_offset + s * layout.pages * 4, *pb_vals)
        offs = [0] * layout.prefixes
        offs[-1] = last_off
        struct.pack_into(f"<{layout.prefixes}H", buf, layout.offsets_offset + s * layout.prefixes * 2, *offs)
        for j, (pos, val) in enumerate(recs):
            struct.pack_into("<H", buf, layout.source_records + (cursor + j) * 2, pos)
            buf[values_offset + cursor + j] = val
        cursor += len(recs)
    return buf


class TestArm5ElasticAndLiveCsfShadowsStatic(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shadow_csf, cls.config, cls.accounting = _load_shadow_modules()

    def test_dsv41_exact_csf_sub_arena_byte_offsets_and_alignment(self) -> None:
        csf = self.shadow_csf
        self.assertEqual(csf.align_csf_record_capacity(0), 16)
        self.assertEqual(csf.align_csf_record_capacity(1), 16)
        self.assertEqual(csf.align_csf_record_capacity(16), 16)
        self.assertEqual(csf.align_csf_record_capacity(17), 32)
        self.assertEqual(csf.align_csf_record_capacity(500), 512)

        # Reject zero or unaligned capacities.
        for bad_cap in (0, 4, 8, 15, 17, 20):
            with self.assertRaises(ValueError):
                csf.CompactCsfSubArenaLayout(
                    rows=2304, columns=160, quantization="mxfp4",
                    storage_experts=200, sections=2, record_capacity=bad_cap,
                )

        # DSV4.1 DP4-EP4 W13 (first) with K_l=4 -> logical=100, sections=2, S=200, C=512.
        w13 = csf.CompactCsfSubArenaLayout(
            rows=2304, columns=160, quantization="mxfp4",
            storage_experts=200, sections=2, record_capacity=512,
        )
        self.assertEqual(w13.logical_experts, 100)
        self.assertEqual(w13.code_bytes, 46_080)
        self.assertEqual(w13.groups, 720)
        self.assertEqual(w13.pages, 23)
        self.assertEqual(w13.prefixes, 743)
        self.assertEqual(w13.bases_offset, 1_024)
        self.assertEqual(w13.codes_offset, 461_824)
        self.assertEqual(w13.page_bases_offset, 9_677_824)
        self.assertEqual(w13.offsets_offset, 9_696_224)
        self.assertEqual(w13.source_records, 9_993_424)
        self.assertEqual(w13.values_offset, 10_198_224)
        self.assertEqual(w13.total_bytes, 10_300_624)
        planes_w13 = {p.name: p for p in w13.planes}
        self.assertEqual(planes_w13["page_bases"].segment_stride, 92)
        self.assertEqual(planes_w13["page_bases"].slot_stride, 184)
        self.assertEqual(planes_w13["record_positions"].slot_stride, 2048)
        self.assertEqual(planes_w13["record_values"].slot_stride, 1024)

        # DSV4.1 DP4-EP4 W2 (second) with K_l=4 -> logical=100, sections=1, S=100, C=512.
        w2 = csf.CompactCsfSubArenaLayout(
            rows=5120, columns=72, quantization="mxfp4",
            storage_experts=100, sections=1, record_capacity=512,
        )
        self.assertEqual(w2.logical_experts, 100)
        self.assertEqual(w2.code_bytes, 46_080)
        self.assertEqual(w2.groups, 720)
        self.assertEqual(w2.pages, 23)
        self.assertEqual(w2.prefixes, 743)
        self.assertEqual(w2.bases_offset, 1_024)
        self.assertEqual(w2.codes_offset, 513_024)
        self.assertEqual(w2.page_bases_offset, 5_121_024)
        self.assertEqual(w2.offsets_offset, 5_130_224)
        self.assertEqual(w2.source_records, 5_278_832)
        self.assertEqual(w2.values_offset, 5_381_232)
        self.assertEqual(w2.total_bytes, 5_432_432)
        planes_w2 = {p.name: p for p in w2.planes}
        self.assertEqual(planes_w2["page_bases"].slot_stride, 92)

    def test_repack_and_6plane_live_swap_roundtrip_leaves_untouched_slots_identical(self) -> None:
        csf = self.shadow_csf
        for sections, rows, cols in ((2, 128, 32), (1, 256, 32)):
            logical = 6
            s_count = logical * sections
            layout = csf.CompactCsfSubArenaLayout(
                rows=rows, columns=cols, quantization="mxfp4",
                storage_experts=s_count, sections=sections, record_capacity=32,
            )
            # Include both populated native slots and empty/reserved shadow slots (0 records).
            seg_records = [
                [(100 + s * 10 + j, (s * 7 + j + 1) & 0xFF) for j in range((s % 5) + 1)]
                if s < (logical - 2) * sections
                else []
                for s in range(s_count)
            ]
            raw = _build_packed_csf_bytes(layout, seg_records)
            padded = csf.repack_compact_csf_bytes(raw, layout)
            csf.verify_compact_csf_sub_arena_bytes(padded, layout)

            # Unpublished shadow slots must carry exact sub-arena origin page_bases[s, :] == s * C.
            for empty_s in range((logical - 2) * sections, s_count):
                pb = struct.unpack_from(
                    f"<{layout.pages}I",
                    padded,
                    layout.page_bases_offset + empty_s * layout.pages * 4,
                )
                self.assertEqual(pb, (empty_s * layout.record_capacity,) * layout.pages)

            # Simulate 6-plane P2P live swap from home logical expert 1 -> shadow slot 5.
            before = bytes(padded)
            csf.simulate_6plane_csf_swap(
                padded, before, layout, src_logical_expert=1, dst_logical_expert=5
            )
            csf.verify_compact_csf_sub_arena_bytes(padded, layout)

            # Verify swapped slot 5 matches home expert 1's records and rebased page_bases.
            for sec in range(sections):
                src_s = 1 * sections + sec
                dst_s = 5 * sections + sec
                src_recs = seg_records[src_s]
                dst_pb = struct.unpack_from(
                    f"<{layout.pages}I",
                    padded,
                    layout.page_bases_offset + dst_s * layout.pages * 4,
                )
                self.assertEqual(dst_pb[0], dst_s * layout.record_capacity)
                for j, (pos, val) in enumerate(src_recs):
                    got_pos = struct.unpack_from(
                        "<H", padded, layout.source_records + (dst_pb[0] + j) * 2
                    )[0]
                    got_val = padded[layout.values_offset + dst_pb[0] + j]
                    self.assertEqual((got_pos, got_val), (pos, val))

            # Every untouched logical slot (0, 1, 2, 3, 4) must remain byte-identical across all 6 planes.
            for untouched in (0, 1, 2, 3, 4):
                for plane in layout.planes:
                    off = plane.offset + untouched * plane.slot_stride
                    self.assertEqual(
                        padded[off : off + plane.slot_stride],
                        before[off : off + plane.slot_stride],
                    )

    def test_dp_ep_shadow_accounting_uses_full_intermediate_and_aligned_capacities(self) -> None:
        acc = self.accounting
        csf = self.shadow_csf
        # Small synthetic 2-layer, 8-expert DP4 model with inter=256, hidden=512 (full inter per rank!).
        text = {
            "hidden_size": 512,
            "moe_intermediate_size": 256,
            "num_hidden_layers": 2,
            "n_routed_experts": 8,
        }
        tensors = {}
        for layer in range(2):
            for expert in range(8):
                # Layer 0 max w3=20, w1=10 -> cap_w13=align16(20)=32; max w2=5 -> cap_w2=16.
                # Layer 1 budget=0 -> must report 0 capacity and 0 bytes.
                tensors[f"layers.{layer}.ffn.experts.{expert}.w3.scale.mxfp4_csf_exceptions"] = {
                    "nbytes": (20 if expert == 7 else 4) * 4
                }
                tensors[f"layers.{layer}.ffn.experts.{expert}.w1.scale.mxfp4_csf_exceptions"] = {
                    "nbytes": 10 * 4
                }
                tensors[f"layers.{layer}.ffn.experts.{expert}.w2.scale.mxfp4_csf_exceptions"] = {
                    "nbytes": 5 * 4
                }
        w13_caps, w2_caps = acc.dp_ep_shadow_csf_layer_capacities(
            checkpoint_tensors=tensors,
            num_shadow_experts=2,
            layer_shadow_experts=(2, 0),
            text=text,
        )
        self.assertEqual(w13_caps, (32, 0))
        self.assertEqual(w2_caps, (16, 0))

        # Exact byte delta MUST use full inter=256 (NOT inter // 4 = 64!).
        got_bytes = acc.dp_ep_shadow_csf_scale_bytes(
            4,
            checkpoint_tensors=tensors,
            num_shadow_experts=2,
            layer_shadow_experts=(2, 0),
            text=text,
        )
        expected_w13_delta = (
            csf.CompactCsfSubArenaLayout(
                rows=256, columns=16, quantization="mxfp4", storage_experts=2 * (2 + 2), sections=2, record_capacity=32
            ).total_bytes
            - csf.CompactCsfSubArenaLayout(
                rows=256, columns=16, quantization="mxfp4", storage_experts=2 * 2, sections=2, record_capacity=32
            ).total_bytes
        )
        expected_w2_delta = (
            csf.CompactCsfSubArenaLayout(
                rows=512, columns=8, quantization="mxfp4", storage_experts=2 + 2, sections=1, record_capacity=16
            ).total_bytes
            - csf.CompactCsfSubArenaLayout(
                rows=512, columns=8, quantization="mxfp4", storage_experts=2, sections=1, record_capacity=16
            ).total_bytes
        )
        self.assertEqual(got_bytes, expected_w13_delta + expected_w2_delta)

    def test_shadow_caps_fail_closed_profile_reads_and_elastic_bytes(self) -> None:
        cfg = self.config
        self.assertEqual(cfg.MAX_EP_SHADOW_EXPERTS, 64)
        self.assertEqual(cfg.MAX_ELASTIC_EP_SHADOW_EXPERTS, 16)
        with self.assertRaises(ValueError):
            cfg.dp_ep_shadow_experts_bytes(4, num_shadow_experts=65)

        per_expert = 18_800_656
        map_bytes = 384 * 4
        budgets = [8] * 10 + [0] * 30
        self.assertEqual(
            cfg.dp_ep_shadow_experts_bytes(4, num_shadow_experts=8, layer_shadow_experts=budgets),
            10 * (8 * per_expert + map_bytes),
        )

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "profile.json"
            # Missing file fails closed.
            with self.assertRaises(ValueError):
                cfg.read_ep_shadow_layer_budgets(p, num_layers=40, max_shadow_experts=8)
            # Invalid JSON fails closed.
            p.write_text("{not-json", encoding="utf-8")
            with self.assertRaises(ValueError):
                cfg.read_ep_shadow_layer_budgets(p, num_layers=40, max_shadow_experts=8)
            # Legacy uniform profile without shadow_experts returns None.
            p.write_text(json.dumps({"counts": [[1] * 384 for _ in range(40)]}), encoding="utf-8")
            self.assertIsNone(cfg.read_ep_shadow_layer_budgets(p, num_layers=40, max_shadow_experts=32))
            # Valid elastic profile within K <= 16.
            p.write_text(json.dumps({"counts": [[1] * 384 for _ in range(40)], "shadow_experts": budgets}), encoding="utf-8")
            self.assertEqual(cfg.read_ep_shadow_layer_budgets(p, num_layers=40, max_shadow_experts=8), tuple(budgets))
            # Elastic profile rejects K > 16.
            with self.assertRaises(ValueError):
                cfg.read_ep_shadow_layer_budgets(p, num_layers=40, max_shadow_experts=17)
            # Elastic profile rejects all-zero budgets.
            p.write_text(json.dumps({"shadow_experts": [0] * 40}), encoding="utf-8")
            with self.assertRaises(ValueError):
                cfg.read_ep_shadow_layer_budgets(p, num_layers=40, max_shadow_experts=8)

    def test_shadow_profile_path_replacement_is_rejected(self) -> None:
        cfg = self.config
        old_budgets = [8] * 10 + [0] * 30
        new_budgets = [4] * 10 + [0] * 30
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "profile.json"
            replacement = Path(tmp) / "replacement.json"
            profile.write_text(json.dumps({"shadow_experts": old_budgets}), encoding="utf-8")
            replacement.write_text(json.dumps({"shadow_experts": new_budgets}), encoding="utf-8")
            original_fdopen = cfg.os.fdopen

            def replace_after_open(fd, mode, *args, **kwargs):
                stream = original_fdopen(fd, mode, *args, **kwargs)
                os.replace(replacement, profile)
                return stream

            with mock.patch.object(cfg.os, "fdopen", side_effect=replace_after_open):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    cfg.read_ep_shadow_layer_budgets(
                        profile, num_layers=40, max_shadow_experts=8
                    )
            self.assertEqual(
                cfg.read_ep_shadow_layer_budgets(
                    profile, num_layers=40, max_shadow_experts=8
                ),
                tuple(new_budgets),
            )

    def test_shadow_profile_snapshot_rejects_non_regular_and_oversized(self) -> None:
        cfg = self.config
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "profile.fifo"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                cfg.read_ep_shadow_layer_budgets(fifo, num_layers=40, max_shadow_experts=8)

            oversized = Path(tmp) / "oversized.json"
            with open(oversized, "wb") as stream:
                stream.truncate((128 << 20) + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                cfg.read_ep_shadow_layer_budgets(
                    oversized, num_layers=40, max_shadow_experts=8
                )

    def test_container_fields_weights_and_manifest_contract_wiring(self) -> None:
        comp_w = (REPO_ROOT / "hyperflare_recipes/components/weights.py").read_text(encoding="utf-8")
        self.assertIn("'nvfp4_csf'", comp_w)
        self.assertIn(
            "('b12x._lib.quant.nvfp4_csf.Nvfp4CsfDecoder', ('first', 'second', 'indexed_scales'))",
            comp_w,
        )
        self.assertIn("('b12x._lib.quant.csf_blocks.Nvfp4CompactBlockPlane', ('scales',))", comp_w)
        self.assertIn("('b12x._lib.quant.csf_blocks.CsfBlockPayload', ('storage',))", comp_w)
        self.assertNotIn("'active'", comp_w)

        ds41_w = (REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/weights.py").read_text(encoding="utf-8")
        self.assertIn('impl = getattr(experts, "_impl", experts)', ds41_w)
        self.assertIn('if hasattr(payload, "slot_record_capacity"):', ds41_w)
        self.assertIn("gate_bias values must be finite", ds41_w)

        rec = (REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/recipe.py").read_text(encoding="utf-8")
        for key in (
            '"ep_shadow_layer_experts"',
            '"ep_shadow_csf_w13_record_capacity"',
            '"ep_shadow_csf_w2_record_capacity"',
        ):
            self.assertIn(key, rec)
        self.assertIn("layer_shadow_experts = self._ep_shadow_layer_budgets()", rec)
        self.assertNotIn("_ep_shadow_per_layer_slots", rec)

    def test_real_checkpoint_csf_header_inspection_manifest_and_weight_accounting(self) -> None:
        """Verify CSF capacities emit and adjust_weights_bytes works on real Checkpoint objects (no .tensors)."""
        import dataclasses
        import enum
        from types import SimpleNamespace

        csf_mod, cfg_mod, acct = _load_shadow_modules()

        def _write_safetensors(path: Path, tensor_nbytes: dict[str, tuple[list[int], int]]) -> None:
            header = {}
            offset = 0
            for name, (shape, nbytes) in tensor_nbytes.items():
                header[name] = {"dtype": "U32", "shape": shape, "data_offsets": [offset, offset + nbytes]}
                offset += nbytes
            raw_header = json.dumps(header).encode("utf-8")
            path.parent.mkdir(parents=True, exist_ok=True)
            # Only header bytes are inspected; write header + zeroed placeholder only for tiny sizes.
            with path.open("wb") as fh:
                fh.write(struct.pack("<Q", len(raw_header)))
                fh.write(raw_header)

        # Build a tiny 2-layer / 4-expert geometry test for container + flat safetensors header scanning.
        mini_text = {**acct.TEXT_GEOMETRY, "num_hidden_layers": 2, "n_routed_experts": 4}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1) lil-mxfp4-csf-checkpoint/1 container layout (metadata/ + tensors/ + manifest.json).
            container = root / "csf_container"
            (container / "metadata").mkdir(parents=True)
            (container / "metadata" / "config.json").write_text("{}", encoding="utf-8")
            entries: dict[str, tuple[list[int], int]] = {}
            for layer, (w3_c, w1_c, w2_c) in enumerate(((12, 20, 9), (40, 33, 18))):
                for e in range(4):
                    entries[f"layers.{layer}.ffn.experts.{e}.w3.scale.mxfp4_csf_exceptions"] = ([w3_c], 4 * w3_c)
                    entries[f"layers.{layer}.ffn.experts.{e}.w1.scale.mxfp4_csf_exceptions"] = ([w1_c], 4 * w1_c)
                    entries[f"layers.{layer}.ffn.experts.{e}.w2.scale.mxfp4_csf_exceptions"] = ([w2_c], 4 * w2_c)
            _write_safetensors(container / "tensors" / "shard-0.safetensors", entries)
            (container / "manifest.json").write_text(
                json.dumps({"shards": [{"file": "shard-0.safetensors"}]}), encoding="utf-8"
            )
            meta_from_meta = acct.inspect_checkpoint_csf_shadow_metadata(container / "metadata", text=mini_text)
            meta_from_root = acct.inspect_checkpoint_csf_shadow_metadata(container, text=mini_text)
            self.assertEqual(meta_from_meta, ((32, 48), (16, 32), "mxfp4"))
            self.assertEqual(meta_from_root, meta_from_meta)

            # 2) Flat safetensors directory with model.safetensors.index.json.
            flat = root / "flat_csf"
            flat.mkdir()
            _write_safetensors(flat / "part-0.safetensors", entries)
            (flat / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {k: "part-0.safetensors" for k in entries}}), encoding="utf-8"
            )
            self.assertEqual(
                acct.inspect_checkpoint_csf_shadow_metadata(flat, text=mini_text),
                ((32, 48), (16, 32), "mxfp4"),
            )

            # 3) Native-scale directory (no CSF exceptions) returns None without error.
            native_dir = root / "native_only"
            native_dir.mkdir()
            (native_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"layers.0.ffn.experts.0.w3.scale": "part-0.safetensors"}}),
                encoding="utf-8",
            )
            self.assertIsNone(acct.inspect_checkpoint_csf_shadow_metadata(native_dir, text=mini_text))

            # 4) Minimal partial test container (like test_csf_checkpoint.py) returns None cleanly.
            partial = root / "partial_container"
            (partial / "metadata").mkdir(parents=True)
            _write_safetensors(
                partial / "tensors" / "weights.safetensors",
                {"experts.0.w1.scale.mxfp4_csf_exceptions": ([1], 4)},
            )
            (partial / "manifest.json").write_text(
                json.dumps({"shards": [{"file": "weights.safetensors"}]}), encoding="utf-8"
            )
            self.assertIsNone(acct.inspect_checkpoint_csf_shadow_metadata(partial / "metadata", text=mini_text))

            # 5) dp_ep_shadow_csf_scale_bytes_from_capacities matches tensor-mapping accounting bit-for-bit.
            tensor_objs = {k: SimpleNamespace(shape=tuple(s), nbytes=nb) for k, (s, nb) in entries.items()}
            self.assertEqual(
                acct.dp_ep_shadow_csf_scale_bytes_from_capacities(
                    2,
                    w13_caps=(32, 48),
                    w2_caps=(16, 32),
                    quantization="mxfp4",
                    num_shadow_experts=1,
                    layer_shadow_experts=(1, 0),
                    text=mini_text,
                ),
                acct.dp_ep_shadow_csf_scale_bytes(
                    2,
                    checkpoint_tensors=tensor_objs,
                    num_shadow_experts=1,
                    layer_shadow_experts=(1, 0),
                    text=mini_text,
                ),
            )

            # 6) compact_csf_bytes_max_exceptions recovers exact per-segment max from raw payload bytes.
            layout = csf_mod.CompactCsfSubArenaLayout(
                rows=64, columns=8, quantization="mxfp4", storage_experts=4, sections=2, record_capacity=32
            )
            seg_records = [
                [(i, (i * 7) % 256) for i in range(cnt)]
                for cnt in (0, 17, 5, 29)
            ]
            raw_payload = _build_packed_csf_bytes(layout, seg_records)
            self.assertEqual(
                csf_mod.compact_csf_bytes_max_exceptions(
                    raw_payload, rows=64, columns=8, quantization="mxfp4", storage_experts=4, sections=2
                ),
                29,
            )

            # 7) Full 40-layer end-to-end execution of recipe.py with a real Checkpoint dataclass (NO .tensors).
            full_container = root / "full_ds41_csf"
            (full_container / "metadata").mkdir(parents=True)
            (full_container / "metadata" / "config.json").write_text("{}", encoding="utf-8")
            full_entries: dict[str, tuple[list[int], int]] = {}
            for layer in range(40):
                w3_c = 10 + (layer % 5) * 4
                w1_c = 12 + (layer % 3) * 4
                w2_c = 8 + (layer % 4) * 3
                for e in range(384):
                    full_entries[f"layers.{layer}.ffn.experts.{e}.w3.scale.mxfp4_csf_exceptions"] = ([w3_c], 4 * w3_c)
                    full_entries[f"layers.{layer}.ffn.experts.{e}.w1.scale.mxfp4_csf_exceptions"] = ([w1_c], 4 * w1_c)
                    full_entries[f"layers.{layer}.ffn.experts.{e}.w2.scale.mxfp4_csf_exceptions"] = ([w2_c], 4 * w2_c)
            _write_safetensors(full_container / "tensors" / "all.safetensors", full_entries)
            (full_container / "manifest.json").write_text(
                json.dumps({"shards": [{"file": "all.safetensors"}]}), encoding="utf-8"
            )

            # Load recipe.py using minimal stdlib stubs matching real ignition.declaration.Checkpoint (no .tensors!).
            saved_modules = {
                k: v for k, v in sys.modules.items()
                if k == "ignition" or k.startswith("ignition.")
                or k == "hyperflare_recipes" or k.startswith("hyperflare_recipes.")
            }
            try:
                for k in list(sys.modules):
                    if k == "ignition" or k.startswith("ignition.") or k.startswith("hyperflare_recipes.recipes.deepseek41"):
                        sys.modules.pop(k, None)

                @dataclasses.dataclass(frozen=True)
                class _StubCheckpoint:
                    alias: str = ""
                    repository: str = ""
                    revision: str = ""
                    architecture: str = ""
                    stored_bytes: int = 0
                    device_bytes: int = 0
                    draft_bytes: int = 0
                    scale_compressed_device_bytes: dict = dataclasses.field(default_factory=dict)
                    ranks: object = None
                    plain_ranks: object = None

                class _StubScope(enum.Enum):
                    NONE = "none"
                    COMBINE = "combine"
                    DEPLOYMENT = "deployment"
                    TARGET_WEIGHT = "target_weight"

                @dataclasses.dataclass(frozen=True)
                class _StubParameterContext:
                    checkpoint: object = None
                    world_size: int | None = None
                    gpus: tuple = ()
                    explicit_flags: frozenset = frozenset()
                    recipe: object = None
                    root: object = None
                    defaults: object = None
                    command: str | None = None

                @dataclasses.dataclass(frozen=True)
                class _StubRecipeParameters:
                    max_concurrency: int = 32
                    max_concurrency_limit: int = 256
                    prefill_chunk: int = 4096
                    speculation: object = None
                    vision: object = None
                    prompt_logprobs: object = None
                    tensor_parallel: int | None = None
                    multi_host: bool = False
                    roce_ring: bool = False
                    roce_chain: bool = False

                    def adjust_weights_bytes(self, weights_bytes: int, context: object) -> int:
                        return weights_bytes

                    def manifest_parameters(self, context: object) -> list:
                        return []

                def _stub_param(default=None, **kwargs):
                    return default

                ign = types.ModuleType("ignition")
                ign.planning = types.SimpleNamespace()
                ign_cap = types.ModuleType("ignition.components.capacity")
                ign_cap.MAX_CONCURRENCY = 256
                ign_cap.request_capacity = lambda n: int(n)
                ign_cap.packed_speculative_shapes = lambda *a, **kw: ()
                ign_decl = types.ModuleType("ignition.declaration")
                ign_decl.Checkpoint = _StubCheckpoint
                ign_decl.RankCosts = lambda *a, **kw: SimpleNamespace(args=a, kwargs=kw)
                ign_decl.RankUsage = lambda *a, **kw: SimpleNamespace(args=a, kwargs=kw)
                ign_decl.Recipe = lambda **kw: SimpleNamespace(**kw)
                ign_decl.SamplingDefaults = lambda **kw: SimpleNamespace(**kw)
                ign_decl.SamplingRange = lambda *a, **kw: SimpleNamespace(args=a, kwargs=kw)
                ign_decl.SpeculativeMethod = lambda *a, **kw: SimpleNamespace(args=a, kwargs=kw)
                ign_err = types.ModuleType("ignition.errors")
                ign_err.UsageError = type("UsageError", (Exception,), {})
                ign_params = types.ModuleType("ignition.parameters")
                ign_params.EXPLICIT_FLAGS_ATTR = "_explicit_flags"
                ign_params.ParameterContext = _StubParameterContext
                ign_params.ParameterScope = _StubScope
                @dataclasses.dataclass(frozen=True)
                class _StubDraftQuant:
                    draft_head_choices: tuple = ()
                    draft_body_choices: tuple = ()
                    markov_head_choices: tuple = ()
                    markov_head_quantization: str | None = None

                @dataclasses.dataclass(frozen=True)
                class _StubScaleCompression:
                    encoding: str | None = "csf"

                @dataclasses.dataclass(frozen=True)
                class _StubEnabled:
                    enabled: bool = False

                @dataclasses.dataclass(frozen=True)
                class _StubStreamOverlap:
                    enabled: bool = True

                @dataclasses.dataclass(frozen=True)
                class _StubTieredOffload:
                    enabled: bool = False
                    offload_only: bool = False
                    uses_shared_extents: bool = False
                    extents_dir: str | None = None
                    offloaded_expert_bytes: int = 0
                    default_predictor_model: str = "deepseek41"

                @dataclasses.dataclass(frozen=True)
                class _StubPromptLogprobs:
                    enabled: bool = False

                @dataclasses.dataclass(frozen=True)
                class _StubVision:
                    separable_encoder: bool = True

                @dataclasses.dataclass(frozen=True)
                class _StubSpeculation:
                    draft_tokens: int = 0
                    max_draft_tokens: int = 0
                    token_capacity: int = 0
                    packed_verification: bool = False
                    draft_prefix_selection: str = "gpu"
                    graph_budget: int = 64
                    method: str = "dspark"
                    widths: tuple = (1,)

                ign_params.PromptLogprobsParameters = _StubPromptLogprobs
                ign_params.RecipeParameters = _StubRecipeParameters
                ign_params.SpeculationParameters = _StubSpeculation
                ign_params.VisionParameters = _StubVision
                ign_params.param = _stub_param
                ign_boot = types.ModuleType("ignition.preparation.bootstrap")
                ign_boot.common_preparation_kwargs = lambda *a, **kw: {}
                hf_params = types.ModuleType("hyperflare_recipes.parameters")
                hf_params.DraftQuantizationParameters = _StubDraftQuant
                hf_params.ExpertScaleCompressionParameters = _StubScaleCompression
                hf_params.NativeDenseActivationsParameters = _StubEnabled
                hf_params.StreamOverlapParameters = _StubStreamOverlap
                hf_params.TieredMoeOffloadParameters = _StubTieredOffload
                tmx_stub = types.ModuleType("hyperflare_recipes.recipes.deepseek41.trellismx")
                tmx_stub.resolve_trellismx_source = lambda *a, **kw: None
                tmx_stub.trellismx_predictor_model_tag = lambda *a, **kw: "deepseek41"

                packed_prefill_stub = types.ModuleType("hyperflare_recipes.components.packed_prefill")
                packed_prefill_stub.packed_prefill_shapes = lambda **kw: ()
                packed_prefill_stub.packed_prefill_max_tokens = lambda shapes: 0
                collectives_stub = types.ModuleType("hyperflare_recipes.components.collectives")
                collectives_stub.ep_all_to_all_supports_alias = lambda: False

                pkg_root = types.ModuleType("hyperflare_recipes")
                pkg_root.__path__ = [str(REPO_ROOT / "hyperflare_recipes")]
                pkg_comp = types.ModuleType("hyperflare_recipes.components")
                pkg_comp.__path__ = [str(REPO_ROOT / "hyperflare_recipes/components")]
                pkg_rec = types.ModuleType("hyperflare_recipes.recipes")
                pkg_rec.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes")]
                pkg_ds41 = types.ModuleType("hyperflare_recipes.recipes.deepseek41")
                pkg_ds41.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes/deepseek41")]

                for name, mod in {
                    "ignition": ign,
                    "ignition.components": types.ModuleType("ignition.components"),
                    "ignition.components.capacity": ign_cap,
                    "ignition.declaration": ign_decl,
                    "ignition.errors": ign_err,
                    "ignition.parameters": ign_params,
                    "ignition.preparation": types.ModuleType("ignition.preparation"),
                    "ignition.preparation.bootstrap": ign_boot,
                    "hyperflare_recipes": pkg_root,
                    "hyperflare_recipes.parameters": hf_params,
                    "hyperflare_recipes.components": pkg_comp,
                    "hyperflare_recipes.components.collectives": collectives_stub,
                    "hyperflare_recipes.components.packed_prefill": packed_prefill_stub,
                    "hyperflare_recipes.components.shadow_csf": csf_mod,
                    "hyperflare_recipes.recipes": pkg_rec,
                    "hyperflare_recipes.recipes.deepseek41": pkg_ds41,
                    "hyperflare_recipes.recipes.deepseek41.config": cfg_mod,
                    "hyperflare_recipes.recipes.deepseek41.shadow_accounting": acct,
                    "hyperflare_recipes.recipes.deepseek41.trellismx": tmx_stub,
                }.items():
                    sys.modules[name] = mod

                spec = importlib.util.spec_from_file_location(
                    "hyperflare_recipes.recipes.deepseek41.recipe",
                    REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/recipe.py",
                )
                assert spec is not None and spec.loader is not None
                rec_mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = rec_mod
                spec.loader.exec_module(rec_mod)

                base_ckpt = _StubCheckpoint(
                    alias="deepseek-v4.1-flash",
                    repository=str(full_container),
                    revision="",
                    architecture="DeepseekV41ForCausalLM",
                )
                self.assertFalse(hasattr(base_ckpt, "tensors"))

                # (a) _inspect_deepseek41_replacement populates DeepSeek41Checkpoint CSF capacities.
                inspected = rec_mod._inspect_deepseek41_replacement(full_container / "metadata", base_ckpt)
                self.assertIsInstance(inspected, rec_mod.DeepSeek41Checkpoint)
                self.assertEqual(len(inspected.ep_shadow_csf_w13_record_capacity), 40)
                self.assertEqual(len(inspected.ep_shadow_csf_w2_record_capacity), 40)
                self.assertTrue(all(v >= 16 and v % 16 == 0 for v in inspected.ep_shadow_csf_w13_record_capacity))

                # Uniform shadow params emit signed TARGET_WEIGHT capacities and apply CSF byte delta.
                params = rec_mod.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=4)
                ctx_inspected = _StubParameterContext(checkpoint=inspected, world_size=4)
                manifest = {k: (s, v) for k, s, v in params.manifest_parameters(ctx_inspected)}
                self.assertEqual(
                    manifest["ep_shadow_csf_w13_record_capacity"],
                    (_StubScope.TARGET_WEIGHT, list(inspected.ep_shadow_csf_w13_record_capacity)),
                )
                self.assertEqual(
                    manifest["ep_shadow_csf_w2_record_capacity"],
                    (_StubScope.TARGET_WEIGHT, list(inspected.ep_shadow_csf_w2_record_capacity)),
                )
                native_params = rec_mod.DeepSeek41Parameters(
                    dp_ep=True,
                    ep_shadow_experts=4,
                    expert_scale_compression=hf_params.ExpertScaleCompressionParameters(encoding=None),
                )
                csf_adj = params.adjust_weights_bytes(0, ctx_inspected)
                native_adj = native_params.adjust_weights_bytes(0, ctx_inspected)
                expected_csf = acct.dp_ep_shadow_csf_scale_bytes_from_capacities(
                    4,
                    w13_caps=inspected.ep_shadow_csf_w13_record_capacity,
                    w2_caps=inspected.ep_shadow_csf_w2_record_capacity,
                    quantization="mxfp4",
                    num_shadow_experts=4,
                )
                expected_native = acct.dp_ep_shadow_native_scale_bytes(4, num_shadow_experts=4)
                self.assertEqual(csf_adj - native_adj, expected_csf - expected_native)

                # (b) Elastic profile masks zero-slot layers to 0 in signed manifest capacities.
                elastic_budgets = [4] * 10 + [0] * 30
                elastic_prof = root / "elastic.json"
                elastic_prof.write_text(
                    json.dumps({"counts": [[1] * 384 for _ in range(40)], "shadow_experts": elastic_budgets}),
                    encoding="utf-8",
                )
                elastic_params = rec_mod.DeepSeek41Parameters(
                    dp_ep=True, ep_shadow_experts=4, ep_shadow_profile=str(elastic_prof)
                )
                elastic_manifest = {k: (s, v) for k, s, v in elastic_params.manifest_parameters(ctx_inspected)}
                self.assertEqual(
                    elastic_manifest["ep_shadow_csf_w13_record_capacity"][1][10:],
                    [0] * 30,
                )
                self.assertTrue(
                    all(v >= 16 and v % 16 == 0 for v in elastic_manifest["ep_shadow_csf_w13_record_capacity"][1][:10])
                )

                # (c) Plain Checkpoint(repository=str(local_dir)) (no .tensors, no inspect_replacement) works too.
                ctx_plain = _StubParameterContext(checkpoint=base_ckpt, world_size=4)
                plain_manifest = {k: (s, v) for k, s, v in params.manifest_parameters(ctx_plain)}
                self.assertEqual(
                    plain_manifest["ep_shadow_csf_w13_record_capacity"],
                    manifest["ep_shadow_csf_w13_record_capacity"],
                )
                self.assertEqual(params.adjust_weights_bytes(0, ctx_plain), csf_adj)

                # (d) Online-compressed native-scale HF checkpoint wired from prepare() memory_report.
                hf_ckpt = _StubCheckpoint(
                    alias="deepseek-v4.1-flash",
                    repository="deepseek-ai/DeepSeek-V4.1-Flash-1214",
                    revision="1589ebaad349c28fa53ee02584ff0b48c1728522",
                    architecture="DeepseekV41ForCausalLM",
                )
                ctx_hf = _StubParameterContext(checkpoint=hf_ckpt, world_size=4)
                # Before prepare(): native HF checkpoint has no precomputed CSF capacities.
                pre_manifest = {k: (s, v) for k, s, v in params.manifest_parameters(ctx_hf)}
                self.assertNotIn("ep_shadow_csf_w13_record_capacity", pre_manifest)

                # After prepare(): multi-rank memory_report registers agreed capacities and fails closed on drift.
                plan_stub = SimpleNamespace(parameters=params, checkpoint=hf_ckpt)
                w13_rt = [64] * 40
                w2_rt = [32] * 40
                diverged = SimpleNamespace(
                    memory_report={
                        "ranks": [
                            {"ep_shadow_csf_w13_record_capacity": w13_rt, "ep_shadow_csf_w2_record_capacity": w2_rt},
                            {"ep_shadow_csf_w13_record_capacity": [80] * 40, "ep_shadow_csf_w2_record_capacity": w2_rt},
                        ]
                    }
                )
                with self.assertRaises(ValueError):
                    rec_mod._record_prepared_ep_shadow_csf_capacities(plan_stub, diverged)

                agreed = SimpleNamespace(
                    memory_report={
                        "ranks": [
                            {
                                "ep_shadow_csf_w13_record_capacity": w13_rt,
                                "ep_shadow_csf_w2_record_capacity": w2_rt,
                                "ep_shadow_csf_quantization": "mxfp4",
                            },
                            {
                                "ep_shadow_csf_w13_record_capacity": w13_rt,
                                "ep_shadow_csf_w2_record_capacity": w2_rt,
                                "ep_shadow_csf_quantization": "mxfp4",
                            },
                        ]
                    }
                )
                rec_mod._record_prepared_ep_shadow_csf_capacities(plan_stub, agreed)
                post_manifest = {k: (s, v) for k, s, v in params.manifest_parameters(ctx_hf)}
                self.assertEqual(
                    post_manifest["ep_shadow_csf_w13_record_capacity"],
                    (_StubScope.TARGET_WEIGHT, w13_rt),
                )
                self.assertEqual(
                    post_manifest["ep_shadow_csf_w2_record_capacity"],
                    (_StubScope.TARGET_WEIGHT, w2_rt),
                )
            finally:
                for k in list(sys.modules):
                    if k == "ignition" or k.startswith("ignition.") or k == "hyperflare_recipes" or k.startswith("hyperflare_recipes."):
                        sys.modules.pop(k, None)
                sys.modules.update(saved_modules)

    def test_offline_shadow_planner_scripts_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Elastic budget allocator script.
            counts = [[(layer + 1) * (100 if e == 1 else 1) for e in range(384)] for layer in range(40)]
            counts_path = tmp_path / "counts.json"
            out_path = tmp_path / "elastic.json"
            counts_path.write_text(json.dumps({"counts": counts}), encoding="utf-8")
            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/deepseek41_elastic_shadow_budget.py"),
                    str(counts_path),
                    "--ep-shadow-experts", "8",
                    "--slot-budget", "80",
                    "--output", str(out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            out_data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(out_data["shadow_experts"]), 40)
            self.assertEqual(sum(out_data["shadow_experts"]), 80)
            # Rejects K > 16 for elastic profiles.
            res_bad = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/deepseek41_elastic_shadow_budget.py"),
                    str(counts_path),
                    "--ep-shadow-experts", "17",
                    "--slot-budget", "80",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_bad.returncode, 0)

            # 2. Bundle co-routing profile script.
            trace_path = tmp_path / "trace.jsonl"
            trace_path.write_text(
                "".join(
                    json.dumps({"layer": l, "rank": 0, "expert_ids": [1, 5, 2, 0, 4, 8], "count": 10}) + "\n"
                    for l in range(40)
                ),
                encoding="utf-8",
            )
            res2 = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/deepseek41_shadow_profile.py"),
                    str(trace_path),
                    "--ep-shadow-experts", "1",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res2.returncode, 0, res2.stderr)
            self.assertEqual(len(json.loads(res2.stdout)["expert_ids"]), 40)

            # 3. Peak-rank compute balancer script.
            bal_counts = [[[10 if (r == 0 and e in (1, 2)) else 0 for e in range(384)] for r in range(4)] for _ in range(40)]
            bal_path = tmp_path / "bal.json"
            bal_path.write_text(json.dumps(bal_counts), encoding="utf-8")
            res3 = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/deepseek41_shadow_balance.py"),
                    str(bal_path),
                    "--ep-shadow-experts", "1",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res3.returncode, 0, res3.stderr)
            self.assertEqual(len(json.loads(res3.stdout)["expert_ids"]), 40)

            # 4. Synchronized wave endpoint optimizer script.
            wave_path = tmp_path / "wave.jsonl"
            wave_path.write_text(
                "".join(
                    json.dumps({"wave": 0, "layer": l, "rank": 0, "expert_ids": [1, 5, 2, 0, 4, 8], "count": 5}) + "\n"
                    for l in range(40)
                ),
                encoding="utf-8",
            )
            res4 = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/deepseek41_shadow_wave.py"),
                    str(wave_path),
                    "--ep-shadow-experts", "1",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res4.returncode, 0, res4.stderr)
            self.assertEqual(len(json.loads(res4.stdout)["expert_ids"]), 40)


if __name__ == "__main__":
    unittest.main()

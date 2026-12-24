# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for Arm 3 DP-EP verify TBO, overlap, receive-cap, and slab sizing."""

from __future__ import annotations

import ast
from collections.abc import Mapping
import pathlib
import types
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PKG = REPO_ROOT / "hyperflare_recipes"
DECODER_PATH = PKG / "recipes/deepseek41/decoder.py"
BOOTSTRAP_PATH = PKG / "recipes/deepseek41/bootstrap.py"
RECIPE_PATH = PKG / "recipes/deepseek41/recipe.py"
CONFIG_PATH = PKG / "recipes/deepseek41/config.py"
QUALIFY_PATH = REPO_ROOT / "qualify/deepseek41_dp_ep.py"
DOC_PATH = REPO_ROOT / "docs/models/deepseek.md"


def _load_config_helpers() -> dict:
    src = CONFIG_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename="config.py")
    keep_names = {
        "TEXT_GEOMETRY",
        "DRAFT_DEFAULT_TOP_K",
        "EP_NUM_BANKS",
        "EP_MAX_LOCAL_TOKENS",
        "DP_EP_VERIFY_TBO_MIN_TOKENS",
        "_align_up",
        "mxfp8_packed_bytes",
        "_ep_channel_bytes",
        "can_alias_draft_ep_collective",
        "dp_ep_collective_bytes",
    }
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id in keep_names for t in targets):
                nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in keep_names:
            nodes.append(node)
    ns: dict = {
        "mxfp8_packed_bytes": lambda rows, cols: rows * cols + rows * (cols // 32),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "config.py", "exec"), ns)
    return ns


def _load_sizing_helpers() -> dict:
    cfg = _load_config_helpers()
    dec_tree = ast.parse(DECODER_PATH.read_text(encoding="utf-8"), filename="decoder.py")
    dec_names = {
        "_dp_ep_cap_single_strip_receive",
        "_dp_ep_tbo_strip_plan",
        "_choose_ep_strip_tokens",
    }
    dec_nodes = []
    for node in dec_tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(tgt, ast.Name) and tgt.id.startswith("_DP_EP_")
            for tgt in node.targets
        ):
            dec_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in dec_names:
            dec_nodes.append(node)
    boot_tree = ast.parse(BOOTSTRAP_PATH.read_text(encoding="utf-8"), filename="bootstrap.py")
    boot_nodes = [
        node for node in boot_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_max_dp_ep_routed_tokens"
    ]
    rec_tree = ast.parse(RECIPE_PATH.read_text(encoding="utf-8"), filename="recipe.py")
    rec_methods = {
        "effective_ep_slab_max_local_tokens",
        "effective_ep_tbo_slab_max_local_tokens",
        "effective_ep_tbo_hetero_recv_tokens",
        "effective_ep_max_local_tokens",
        "effective_ep_hetero_peer_max_tokens",
    }
    rec_nodes = []
    for node in rec_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "DeepSeek41Parameters":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in rec_methods:
                    rec_nodes.append(item)
    ns: dict = {
        "Mapping": Mapping,
        "EP_MAX_LOCAL_TOKENS": cfg["EP_MAX_LOCAL_TOKENS"],
        "DP_EP_VERIFY_TBO_MIN_TOKENS": cfg["DP_EP_VERIFY_TBO_MIN_TOKENS"],
        "decoder_suffix_capacity": lambda *args, **kwargs: 0,
    }
    exec(compile(ast.Module(body=dec_nodes + boot_nodes + rec_nodes, type_ignores=[]), "arm3_helpers.py", "exec"), ns)
    ns.update(cfg)
    return ns


class TestArm3VerifyTboAndSizingStatic(unittest.TestCase):
    def setUp(self) -> None:
        self.ns = _load_sizing_helpers()

    def test_verify_tbo_custom_floor_78_192_627_strip_planning(self) -> None:
        plan = self.ns["_dp_ep_tbo_strip_plan"]
        for floor in (78, 192, 627):
            for mode in ("verify", "decode"):
                self.assertEqual(
                    plan(mode, floor - 1, 4096, dp_ep_prefill_tbo=False, dp_ep_verify_tbo=True,
                         overlap_enabled=True, dp_ep_verify_tbo_min_tokens=floor),
                    (floor - 1, 1, False),
                )
                self.assertEqual(
                    plan(mode, floor, 4096, dp_ep_prefill_tbo=False, dp_ep_verify_tbo=True,
                         overlap_enabled=True, dp_ep_verify_tbo_min_tokens=floor),
                    ((floor + 1) // 2, 2, True),
                )
                self.assertEqual(
                    plan(mode, floor, 4096, dp_ep_prefill_tbo=False, dp_ep_verify_tbo=True,
                         overlap_enabled=False, dp_ep_verify_tbo_min_tokens=floor),
                    (floor, 1, False),
                )
        # Draft graphs are never split even at floor=78.
        self.assertEqual(
            plan("draft", 192, 4096, dp_ep_prefill_tbo=True, dp_ep_verify_tbo=True,
                 overlap_enabled=True, dp_ep_verify_tbo_min_tokens=78),
            (192, 1, False),
        )

    def test_single_strip_receive_cap_and_coexec_peer_safety(self) -> None:
        cap_receive = self.ns["_dp_ep_cap_single_strip_receive"]
        max_routed = self.ns["_max_dp_ep_routed_tokens"]
        slab_fn = self.ns["effective_ep_slab_max_local_tokens"]
        max_local_fn = self.ns["effective_ep_max_local_tokens"]
        peer_cap_fn = self.ns["effective_ep_hetero_peer_max_tokens"]

        def make_params(*, prefill_tbo: bool, verify_tbo: bool, floor: int, coexec: bool, hetero: int):
            p = types.SimpleNamespace(
                dp_ep=True,
                dp_ep_prefill_tbo=prefill_tbo,
                dp_ep_verify_tbo=verify_tbo,
                dp_ep_verify_tbo_min_tokens=floor,
                dp_ep_coexec_prefill=coexec,
                ep_hetero_recv_tokens=hetero,
                prefill_chunk=4096,
                stream_overlap=types.SimpleNamespace(enabled=True),
                _ep_token_envelopes=lambda _w: (4096, 1536, hetero // 4),
            )
            p.effective_ep_slab_max_local_tokens = types.MethodType(slab_fn, p)
            p.effective_ep_max_local_tokens = types.MethodType(max_local_fn, p)
            p.effective_ep_hetero_peer_max_tokens = types.MethodType(peer_cap_fn, p)
            return p

        # Without coexec: verify TBO floor=192 caps single-strip peer bound to 191 (4 * 191 = 764).
        p_no_coexec = make_params(prefill_tbo=True, verify_tbo=True, floor=192, coexec=False, hetero=16384)
        self.assertEqual(p_no_coexec.effective_ep_max_local_tokens(4), 191)
        self.assertEqual(p_no_coexec.effective_ep_hetero_peer_max_tokens(4), 191)
        self.assertEqual(cap_receive(16384, 4, 78, num_strips=1, ep_max_local_tokens=191), 4 * 191)

        # CRITICAL SAFETY CHECK: With --dp-ep-coexec-prefill enabled, coexec_prefill2048 can
        # share a single-strip hetero wave with tokens=78, so peer cap MUST be max(191, 2048) = 2048
        # (never truncating single-strip receive buffers to 4 * 191 = 764!).
        p_coexec = make_params(prefill_tbo=True, verify_tbo=True, floor=192, coexec=True, hetero=16384)
        self.assertEqual(p_coexec.effective_ep_max_local_tokens(4), 191)
        self.assertEqual(p_coexec.effective_ep_hetero_peer_max_tokens(4), 2048)
        self.assertEqual(cap_receive(16384, 4, 78, num_strips=1, ep_max_local_tokens=2048), 4 * 2048)
        self.assertEqual(cap_receive(4096, 4, 78, num_strips=1, ep_max_local_tokens=2048), 4096)

        # Multi-strip waves retain min(hetero, world_size * strip_runtime_cap).
        self.assertEqual(cap_receive(8192, 4, 2048, num_strips=2, ep_max_local_tokens=191), 8192)
        self.assertEqual(
            max_routed(
                world_size=4,
                ep_slab_max_local=2048,
                ep_tbo_slab_max_local=2048,
                ep_max_local_tokens=1023,
                ep_hetero_recv_tokens=16384,
                prefill_capacities=(128, 512, 4096),
                batch_capacities=(1, 32),
                dp_ep_prefill_tbo=True,
                overlap_enabled=True,
            ),
            8192,
        )

    def test_active_threshold_gating_for_slabs_and_tbo_hetero_manifest(self) -> None:
        slab_fn = self.ns["effective_ep_slab_max_local_tokens"]
        tbo_slab_fn = self.ns["effective_ep_tbo_slab_max_local_tokens"]
        tbo_hetero_fn = self.ns["effective_ep_tbo_hetero_recv_tokens"]

        def make_stub(prefill_tok: int, decode_tok: int, *, prefill_tbo: bool, verify_tbo: bool, overlap: bool = True):
            s = types.SimpleNamespace(
                dp_ep=True,
                dp_ep_prefill_tbo=prefill_tbo,
                dp_ep_verify_tbo=verify_tbo,
                dp_ep_verify_tbo_min_tokens=627,
                ep_hetero_recv_tokens=16384,
                stream_overlap=types.SimpleNamespace(enabled=overlap),
                _ep_token_envelopes=lambda _w: (prefill_tok, decode_tok, 4096),
            )
            s.effective_ep_slab_max_local_tokens = types.MethodType(slab_fn, s)
            s.effective_ep_tbo_slab_max_local_tokens = types.MethodType(tbo_slab_fn, s)
            return s

        # Below-threshold or odd prefill catalogs must NOT shrink slab or declare prefill TBO hetero budget.
        for prefill_tok in (512, 768, 1025):
            st = make_stub(prefill_tok, 1536, prefill_tbo=True, verify_tbo=True)
            self.assertEqual(slab_fn(st, 4), 4096)
            self.assertEqual(tbo_hetero_fn(st, 4), 0)
        # Active even 4096 prefill TBO splits to 2048 and declares 8192 hetero budget.
        st4k = make_stub(4096, 1536, prefill_tbo=True, verify_tbo=False)
        self.assertEqual(slab_fn(st4k, 4), 2048)
        self.assertEqual(tbo_hetero_fn(st4k, 4), 8192)

    def test_prefill_only_tbo_channel_saves_vram_when_verify_tbo_off(self) -> None:
        coll_bytes = self.ns["dp_ep_collective_bytes"]
        shared = coll_bytes(
            4,
            max_local_tokens=2048,
            tbo_max_local_tokens=2048,
            dispatch_codec="mxfp8",
            combine_codec="bf16",
            prefill_dispatch_codec="mxfp4",
            prefill_combine_codec="bf16",
            prefill_only_tbo=False,
        )
        dedicated = coll_bytes(
            4,
            max_local_tokens=2048,
            tbo_max_local_tokens=2048,
            dispatch_codec="mxfp8",
            combine_codec="bf16",
            prefill_dispatch_codec="mxfp4",
            prefill_combine_codec="bf16",
            prefill_only_tbo=True,
        )
        # Exact savings for DP4 2048-token alt channel: 2 banks * 2560 B/tok + 2560 B/tok unpack = 7680 B/tok -> 60 MiB.
        self.assertEqual(shared - dedicated, 4 * 2048 * (2 * 2560 + 2560))
        self.assertEqual(shared - dedicated, 60 * 1024 * 1024)

    def test_cli_flags_and_wiring_present(self) -> None:
        recipe = RECIPE_PATH.read_text(encoding="utf-8")
        qual = QUALIFY_PATH.read_text(encoding="utf-8")
        boot = BOOTSTRAP_PATH.read_text(encoding="utf-8")
        dec = DECODER_PATH.read_text(encoding="utf-8")
        docs = DOC_PATH.read_text(encoding="utf-8")

        for flag in ("--dp-ep-verify-tbo-min-tokens", "--dp-ep-tbo-reserve-sms"):
            self.assertIn(flag, recipe)
            self.assertIn(flag, qual)
            self.assertIn(flag, docs)
        self.assertIn("prefill_owns_alt =", boot)
        self.assertIn("ep_max_local_tokens=config.ep_hetero_peer_max_tokens", boot)
        self.assertIn("tbo_reserve_sms = self.dp_ep_tbo_reserve_sms if self.ep_a2a_alt is not None else 0", dec)


if __name__ == "__main__":
    unittest.main()

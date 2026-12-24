# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for #407 language_model_only weight-loader filtering."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from hyperflare_recipes.recipes.deepseek41 import dfly2_weights, weights as ds_weights


def test_deepseek_weight_loader_language_model_only_excludes_vision_and_bias_vl(monkeypatch):
    all_names = {
        "embed.weight",
        "norm.weight",
        "head.weight",
        "layers.0.attn.wq_a.weight",
        "layers.0.ffn.gate.bias",
        "layers.0.ffn.gate.bias_vl",
        "layers.0.engram.embed.weight",
        "mtp.0.ffn.gate.bias_vl",
        "vision.encoder.weight",
        "aligner.proj.weight",
        "image_newline",
    }
    monkeypatch.setattr(
        ds_weights.BlockFP8WeightLoader,
        "_selected_names",
        lambda self: set(all_names),
    )

    loader_mm = object.__new__(ds_weights.DeepSeekWeightLoader)
    loader_mm.dspark = True
    loader_mm.language_model_only = False
    loader_mm.trellismx_source = None
    selected_mm = loader_mm._selected_names()
    assert "vision.encoder.weight" in selected_mm
    assert "aligner.proj.weight" in selected_mm
    assert "image_newline" in selected_mm
    assert "layers.0.ffn.gate.bias_vl" in selected_mm
    assert "mtp.0.ffn.gate.bias_vl" in selected_mm

    loader_lm = object.__new__(ds_weights.DeepSeekWeightLoader)
    loader_lm.dspark = True
    loader_lm.language_model_only = True
    loader_lm.trellismx_source = None
    selected_lm = loader_lm._selected_names()
    assert "vision.encoder.weight" not in selected_lm
    assert "aligner.proj.weight" not in selected_lm
    assert "image_newline" not in selected_lm
    assert "layers.0.ffn.gate.bias_vl" not in selected_lm
    assert "mtp.0.ffn.gate.bias_vl" not in selected_lm
    assert {"embed.weight", "norm.weight", "head.weight", "layers.0.ffn.gate.bias"} <= selected_lm


def test_dfly2_weights_load_skips_gate_bias_vl_under_language_model_only(monkeypatch):
    loaded: list[str] = []

    class _FakeLoader:
        _sources = {"model.layers.0.ffn.gate.bias_vl"}

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def load_tensor(self, name, **kwargs):
            loaded.append(name)
            if name.endswith("gate.bias_vl"):
                return torch.ones(4)
            return torch.zeros(4)

        def load_mxfp4_experts(self, *args, **kwargs):
            return "experts"

    monkeypatch.setattr(dfly2_weights, "inspect_indexed_checkpoint", lambda s: object())
    monkeypatch.setattr(dfly2_weights, "DirectWeightLoader", _FakeLoader)
    monkeypatch.setattr(dfly2_weights, "_slice_padded_2d", lambda *a, **kw: torch.zeros((4, 4), dtype=torch.bfloat16))
    monkeypatch.setattr(dfly2_weights, "_slice_padded_2d_f32", lambda *a, **kw: torch.zeros((4, 4), dtype=torch.float32))
    monkeypatch.setattr(dfly2_weights, "_slice_padded_1d", lambda *a, **kw: torch.zeros((4,), dtype=torch.float32))
    monkeypatch.setattr(dfly2_weights, "persistent_empty", lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))
    monkeypatch.setattr(dfly2_weights, "allocated_tensor_bytes", lambda dev: 0)

    cfg = SimpleNamespace(
        vision={"enabled": True},
        text={
            "hidden_size": 16,
            "o_groups": 1,
            "num_attention_heads": 4,
            "head_dim": 4,
            "o_lora_rank": 4,
            "q_lora_rank": 4,
            "moe_intermediate_size": 32,
            "swiglu_limit": 7.0,
        },
        draft=SimpleNamespace(
            layers=1,
            experts=2,
            correction_intermediate=128,
            target_kv_layers=(),
        ),
    )
    shard = SimpleNamespace(
        rank=0,
        world_size=1,
        padded_partition=lambda n, alignment=1: (0, n),
        partition=lambda n, alignment=1: (0, n),
    )

    loaded.clear()
    # Stop cleanly once layer 0 is loaded by letting missing correction tensors raise after layer loop;
    # instead patch range/final tensors cleanly via _FakeLoader returning zeros.
    w_lm = dfly2_weights.DFly2Weights.load(
        "/tmp/unused", cfg, torch.device("cpu"), shard=shard, target_head=torch.zeros((64, 16), dtype=torch.bfloat16),
        language_model_only=True,
    )
    assert w_lm.layers[0].experts.vision_correction is None
    assert "model.layers.0.ffn.gate.bias_vl" not in loaded

    loaded.clear()
    w_mm = dfly2_weights.DFly2Weights.load(
        "/tmp/unused", cfg, torch.device("cpu"), shard=shard, target_head=torch.zeros((64, 16), dtype=torch.bfloat16),
        language_model_only=False,
    )
    assert w_mm.layers[0].experts.vision_correction is not None
    assert "model.layers.0.ffn.gate.bias_vl" in loaded

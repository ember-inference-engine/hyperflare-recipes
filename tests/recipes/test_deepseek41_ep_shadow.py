# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and wiring tests for opt-in --ep-shadow-experts DeepSeek-V4.1 hot-expert shadow replication."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie._ep_shadow import native_expert_owner_and_slot, plan_ep_routes_with_shadow
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, SpeculationParameters
from ignition.preparation.rebuild_manifest import Opaque, declare_weights, rebuild_weights_metadata

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds41_bootstrap
from hyperflare_recipes.recipes.deepseek41 import config as ds41_config
from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder
from hyperflare_recipes.recipes.deepseek41 import recipe as ds41_recipe
from hyperflare_recipes.recipes.deepseek41 import weights as ds41_weights
from qualify import deepseek41_dp_ep as qualifier_mod


def _fake_sm120_context(*, world_size: int = 4, explicit_flags: frozenset[str] = frozenset()) -> ParameterContext:
    gpus = tuple(SimpleNamespace(capability=(12, 0), integrated=False) for _ in range(world_size))
    return ParameterContext(
        checkpoint=None,
        gpus=gpus,
        world_size=world_size,
        explicit_flags=explicit_flags,
    )


def test_dp_ep_shadow_experts_bytes_exact_geometry() -> None:
    assert ds41_config.dp_ep_shadow_experts_bytes(1, num_shadow_experts=8) == 0
    assert ds41_config.dp_ep_shadow_experts_bytes(4, num_shadow_experts=0) == 0
    with pytest.raises(ValueError, match="non-negative integer"):
        ds41_config.dp_ep_shadow_experts_bytes(4, num_shadow_experts=-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        ds41_config.dp_ep_shadow_experts_bytes(4, num_shadow_experts=True)  # type: ignore[arg-type]

    # DeepSeek-V4.1: hidden=5120, inter=2304, 40 layers, 384 routed experts.
    # w13 FP4: 4608 * 2560 = 11,796,480; w13 scales: 4608 * 160 = 737,280
    # w2  FP4: 5120 * 1152 = 5,898,240;  w2  scales: 5120 * 72  = 368,640
    # per-expert global scales: 4 * 4 = 16 -> 18,800,656 B/expert; map: 384 * 4 = 1,536 B/layer.
    per_expert = 18_800_656
    per_layer_map = 384 * 4
    assert ds41_config.dp_ep_shadow_experts_bytes(4, num_shadow_experts=4) == 40 * (4 * per_expert + per_layer_map)
    assert ds41_config.dp_ep_shadow_experts_bytes(4, num_shadow_experts=8) == 40 * (8 * per_expert + per_layer_map)
    assert ds41_config.dp_ep_shadow_experts_bytes(4, num_shadow_experts=16) == 40 * (16 * per_expert + per_layer_map)


def test_ep_shadow_parameters_validation_and_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Dependent option checks when --dp-ep is off.
    with pytest.raises(ValueError, match="--ep-shadow-experts requires --dp-ep"):
        ds41_recipe.DeepSeek41Parameters(dp_ep=False, ep_shadow_experts=4)
    with pytest.raises(ValueError, match="--ep-shadow-profile requires --dp-ep"):
        ds41_recipe.DeepSeek41Parameters(dp_ep=False, ep_shadow_profile="/tmp/p.json")
    with pytest.raises(ValueError, match="--ep-shadow-profile requires --ep-shadow-experts > 0"):
        ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=0, ep_shadow_profile="/tmp/p.json")
    with pytest.raises(ValueError, match="ep_shadow_experts must be an integer"):
        ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=-1)
    with pytest.raises(ValueError, match="ep_shadow_experts must be an integer"):
        ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ep_shadow_experts must be an integer"):
        ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=65)
    with pytest.raises(ValueError, match="ep_shadow_experts must be an integer"):
        ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=289)
    with pytest.raises(ValueError, match="non-empty file path"):
        ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=4, ep_shadow_profile="   ")

    monkeypatch.setattr(ds41_recipe.DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    monkeypatch.setattr(ds41_recipe.DeepSeek41Parameters, "_pcie_ep_supports_shadow", staticmethod(lambda: True))

    # Exceeds the Ember EpShadowContract uniform cap (64).
    with pytest.raises(ValueError, match=r"ep_shadow_experts must be an integer in \[0, 64\]"):
        ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=193)
    p_max_uniform = ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=64)
    p_max_uniform.validate(_fake_sm120_context(world_size=2))
    # Bypassing __post_init__ still fails closed in validate() against the uniform cap.
    p_bypass = ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=64)
    object.__setattr__(p_bypass, "ep_shadow_experts", 65)
    with pytest.raises(UsageError, match=r"must be an integer in \[0, 64\]"):
        p_bypass.validate(_fake_sm120_context(world_size=2))

    # Missing profile file fails closed.
    missing = tmp_path / "missing.json"
    p_missing = ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=4, ep_shadow_profile=str(missing))
    with pytest.raises(UsageError, match="does not exist"):
        p_missing.validate(_fake_sm120_context(world_size=4))

    # Unsupported flashinfer/b12x runtime fails closed.
    monkeypatch.setattr(ds41_recipe.DeepSeek41Parameters, "_pcie_ep_supports_shadow", staticmethod(lambda: False))
    p_valid_no_prof = ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=4)
    with pytest.raises(UsageError, match="shadow_local_expert_id support"):
        p_valid_no_prof.validate(_fake_sm120_context(world_size=4))

    # Valid with shadow support and existing profile.
    monkeypatch.setattr(ds41_recipe.DeepSeek41Parameters, "_pcie_ep_supports_shadow", staticmethod(lambda: True))
    profile = tmp_path / "shadow.json"
    profile.write_text("{}", encoding="utf-8")
    p_ok = ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=8, ep_shadow_profile=str(profile))
    p_ok.validate(_fake_sm120_context(world_size=4))
    p_valid_no_prof.validate(_fake_sm120_context(world_size=4))


def test_ep_shadow_manifest_weights_bytes_and_capacity_relief(tmp_path: Path) -> None:
    ctx = _fake_sm120_context(world_size=4)
    base = ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=0)
    shadow_bias = ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=8)
    profile = tmp_path / "shadow.json"
    profile.write_text("{}", encoding="utf-8")
    shadow_prof = ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=8, ep_shadow_profile=str(profile))

    base_manifest = {name: (scope, value) for name, scope, value in base.manifest_parameters(ctx)}
    assert "ep_shadow_experts" not in base_manifest
    assert "ep_shadow_selection" not in base_manifest

    bias_manifest = {name: (scope, value) for name, scope, value in shadow_bias.manifest_parameters(ctx)}
    assert bias_manifest["ep_shadow_experts"] == (ParameterScope.TARGET_WEIGHT, 8)
    assert bias_manifest["ep_shadow_selection"] == (ParameterScope.TARGET_WEIGHT, "router_correction_bias")

    prof_manifest = {name: (scope, value) for name, scope, value in shadow_prof.manifest_parameters(ctx)}
    assert prof_manifest["ep_shadow_experts"] == (ParameterScope.TARGET_WEIGHT, 8)
    assert prof_manifest["ep_shadow_selection"] == (ParameterScope.TARGET_WEIGHT, "profile")
    assert prof_manifest["ep_shadow_profile_sha256"] == (
        ParameterScope.TARGET_WEIGHT,
        hashlib.sha256(b"{}").hexdigest(),
    )
    assert "ep_shadow_profile_sha256" not in bias_manifest

    base_bytes = base.adjust_weights_bytes(0, ctx)
    shadow_bytes = shadow_bias.adjust_weights_bytes(0, ctx)
    assert shadow_bytes - base_bytes == ds41_config.dp_ep_shadow_experts_bytes(4, num_shadow_experts=8)

    # Capacity relief suggests disabling --ep-shadow-experts both without and with narrow mode.
    relief_plain = shadow_bias.capacity_relief_options(
        lambda cand: "ok" if cand.ep_shadow_experts == 0 else None,
        ctx,
    )
    assert "--ep-shadow-experts 0" in relief_plain

    shadow_narrow = replace(
        shadow_bias,
        max_concurrency=32,
        dp_ep_narrow_max_fleet_concurrency=16,
        speculation=SpeculationParameters(draft_tokens=3),
    )
    relief_narrow = shadow_narrow.capacity_relief_options(
        lambda cand: "ok" if cand.ep_shadow_experts == 0 else None,
        ctx,
    )
    assert "--ep-shadow-experts 0" in relief_narrow


def test_load_ep_shadow_profile_schemas_and_fail_closed(tmp_path: Path) -> None:
    counts_0 = [0, 10, 5, 2, 1, 0, 9, 4]
    counts_1 = [3, 0, 8, 7, 0, 6, 1, 2]

    # 1) {"counts": {"0": ..., "1": ...}}
    p_counts_dict = tmp_path / "counts_dict.json"
    raw = json.dumps({"counts": {"0": counts_0, "1": counts_1}}).encode("utf-8")
    p_counts_dict.write_bytes(raw)
    parsed, digest = ds41_weights.load_ep_shadow_profile(p_counts_dict, num_layers=2, total_experts=8)
    assert digest == hashlib.sha256(raw).hexdigest()
    assert parsed[0] == ("counts", tuple(float(x) for x in counts_0))
    assert parsed[1] == ("counts", tuple(float(x) for x in counts_1))

    # 2) Bare list shorthand for counts
    p_bare_list = tmp_path / "bare_list.json"
    p_bare_list.write_text(json.dumps([counts_0, counts_1]), encoding="utf-8")
    parsed2, _ = ds41_weights.load_ep_shadow_profile(p_bare_list, num_layers=2, total_experts=8)
    assert parsed2 == parsed

    # 3) {"layers": {"0": ..., "1": ...}}
    p_layers = tmp_path / "layers.json"
    p_layers.write_text(json.dumps({"layers": {"0": counts_0, "1": counts_1}}), encoding="utf-8")
    parsed3, _ = ds41_weights.load_ep_shadow_profile(p_layers, num_layers=2, total_experts=8)
    assert parsed3 == parsed

    # 4) {"expert_ids": [[...], [...]]}
    p_ids = tmp_path / "ids.json"
    p_ids.write_text(json.dumps({"expert_ids": [[6, 1, 2], [2, 3, 5]]}), encoding="utf-8")
    parsed_ids, _ = ds41_weights.load_ep_shadow_profile(p_ids, num_layers=2, total_experts=8)
    assert parsed_ids == {0: ("expert_ids", (6, 1, 2)), 1: ("expert_ids", (2, 3, 5))}

    # Fail-closed validation cases.
    bad_payloads = [
        ({"counts": [], "expert_ids": []}, "at most one"),
        ([counts_0], "layer list length"),
        ({"counts": {"0": counts_0}}, "cover layers"),
        ({"counts": {"0": counts_0[:4], "1": counts_1}}, "counts length"),
        ({"counts": {"0": [-1, 0, 0, 0, 0, 0, 0, 0], "1": counts_1}}, "non-negative"),
        ({"counts": {"0": [True, 0, 0, 0, 0, 0, 0, 0], "1": counts_1}}, "non-negative"),
        ({"expert_ids": [[8], [0]]}, "out of range"),
        ({"expert_ids": [[1, 1], [0]]}, "duplicate expert ID"),
        ({"expert_ids": [[True], [0]]}, "out of range"),
    ]
    for idx, (payload, match) in enumerate(bad_payloads):
        bad_path = tmp_path / f"bad_{idx}.json"
        bad_path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            ds41_weights.load_ep_shadow_profile(bad_path, num_layers=2, total_experts=8)

    # 5) Budget-only {"shadow_experts": ...} profile has no routing override but validates budgets.
    budget_only = tmp_path / "budget_only.json"
    budgets = [2, 1]
    raw_budget = json.dumps({"shadow_experts": budgets}).encode("utf-8")
    budget_only.write_bytes(raw_budget)
    parsed_budget, digest_budget = ds41_weights.load_ep_shadow_profile(
        budget_only, num_layers=2, total_experts=8
    )
    assert parsed_budget == {}
    assert digest_budget == hashlib.sha256(raw_budget).hexdigest()
    assert ds41_config.read_ep_shadow_layer_budgets(
        budget_only, num_layers=2, max_shadow_experts=2
    ) == (2, 1)
    # Concurrent routing+shadow_experts still validates both sources.
    mixed = tmp_path / "mixed.json"
    mixed.write_text(
        json.dumps({"expert_ids": [[6, 1], [2, 3]], "shadow_experts": budgets}),
        encoding="utf-8",
    )
    parsed_mixed, _ = ds41_weights.load_ep_shadow_profile(mixed, num_layers=2, total_experts=8)
    assert parsed_mixed == {0: ("expert_ids", (6, 1)), 1: ("expert_ids", (2, 3))}


@pytest.mark.parametrize("layout", ["interleaved", "contiguous"])
def test_plan_layer_ep_shadow_experts_bias_counts_and_sparse_pad(layout: str) -> None:
    world_size, total_experts, local_experts = 4, 16, 4
    # Most negative biases at global IDs 5, 11, 2, 14, 0, 9 ...
    gate_bias = torch.zeros(total_experts, dtype=torch.float32)
    gate_bias[5] = -5.0
    gate_bias[11] = -4.0
    gate_bias[2] = -3.0
    gate_bias[14] = -2.0
    gate_bias[0] = -1.5
    gate_bias[9] = -1.0

    for rank in range(world_size):
        slots, shadow_ids = ds41_weights.plan_layer_ep_shadow_experts(
            rank=rank,
            world_size=world_size,
            total_experts=total_experts,
            num_shadow_experts=2,
            expert_layout=layout,
            gate_bias=gate_bias,
        )
        assert len(slots) == 2
        assert len(set(slots)) == 2
        assert len(shadow_ids) == total_experts
        for slot_idx, ge in enumerate(slots):
            owner, _ = native_expert_owner_and_slot(
                ge, world_size=world_size, local_experts=local_experts, expert_layout=layout
            )
            assert owner != rank
            assert shadow_ids[ge] == local_experts + slot_idx
        # Route oracle confirms shadowed remote experts redirect locally with 0 PCIe sends.
        local_rows, per_peer, stats = plan_ep_routes_with_shadow(
            [list(slots)],
            rank=rank,
            world_size=world_size,
            local_experts=local_experts,
            expert_layout=layout,
            shadow_local_ids=shadow_ids,
        )
        assert stats["remote_sends"] == 0
        assert stats["shadow_local_hits"] == 2
        assert all(len(v) == 0 for v in per_peer.values())
        assert local_rows == [[local_experts, local_experts + 1]]

    # Sparse counts profile with only 1 non-zero remote expert for rank 0 when K=3:
    # weight slots pad to K=3 distinct remote experts while only the active expert maps >= local_experts.
    counts = [0.0] * total_experts
    # Pick a guaranteed-remote expert for rank 0.
    remote_ge = next(
        ge for ge in range(total_experts)
        if native_expert_owner_and_slot(
            ge, world_size=world_size, local_experts=local_experts, expert_layout=layout
        )[0] != 0
    )
    counts[remote_ge] = 42.0
    slots_sparse, ids_sparse = ds41_weights.plan_layer_ep_shadow_experts(
        rank=0,
        world_size=world_size,
        total_experts=total_experts,
        num_shadow_experts=3,
        expert_layout=layout,
        gate_bias=gate_bias,
        profile_entry=("counts", counts),
    )
    assert len(slots_sparse) == 3
    assert len(set(slots_sparse)) == 3
    assert slots_sparse[0] == remote_ge
    assert ids_sparse[remote_ge] == local_experts
    assert sum(1 for v in ids_sparse if v >= 0) == 1
    assert ids_sparse[slots_sparse[1]] == -1
    assert ids_sparse[slots_sparse[2]] == -1

    # Explicit expert_ids profile filters out rank-0 native experts and maps remote experts in order.
    native_0 = next(
        ge for ge in range(total_experts)
        if native_expert_owner_and_slot(
            ge, world_size=world_size, local_experts=local_experts, expert_layout=layout
        )[0] == 0
    )
    remotes_0 = [
        ge for ge in range(total_experts)
        if native_expert_owner_and_slot(
            ge, world_size=world_size, local_experts=local_experts, expert_layout=layout
        )[0] != 0
    ]
    slots_ids, map_ids = ds41_weights.plan_layer_ep_shadow_experts(
        rank=0,
        world_size=world_size,
        total_experts=total_experts,
        num_shadow_experts=2,
        expert_layout=layout,
        profile_entry=("expert_ids", (native_0, remotes_0[3], remotes_0[1])),
    )
    assert slots_ids == (remotes_0[3], remotes_0[1])
    assert map_ids[native_0] == -1
    assert map_ids[remotes_0[3]] == local_experts
    assert map_ids[remotes_0[1]] == local_experts + 1


def test_weight_loader_shadow_slots_narrow_clearing_and_manifest_declaration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    total_experts = 16
    world_size = 4
    local_experts = total_experts // world_size
    shadow_k = 2
    profile_path = tmp_path / "profile.json"
    counts_0 = [0] * total_experts
    counts_0[7] = 100
    counts_0[10] = 80
    counts_0[5] = 60
    profile_path.write_text(json.dumps({"counts": {"0": counts_0}}), encoding="utf-8")

    class _StubLoader(ds41_weights.DeepSeekWeightLoader):
        def __init__(self, *, shard, dp_ep=True, ep_shadow_experts=0, ep_shadow_profile=None, tiered_packer=None):
            self.recorded_expert_prefixes: list[tuple[bool, list[str]]] = []
            manifest = SimpleNamespace(metadata_path=tmp_path, snapshot=tmp_path, tensors={})
            # Avoid reading real checkpoint files in BlockFP8WeightLoader.__init__.
            monkeypatch.setattr(
                ds41_weights.BlockFP8WeightLoader,
                "__init__",
                lambda inner, *a, **kw: setattr(inner, "device", torch.device("cpu")),
            )
            fake_cfg = SimpleNamespace(
                layers=1,
                vision=None,
                draft=SimpleNamespace(experts=8),
                text={
                    "hidden_size": 64,
                    "moe_intermediate_size": 32,
                    "n_routed_experts": total_experts,
                    "num_experts_per_tok": 2,
                    "swiglu_limit": 7.0,
                    "kv_source_layer_ids": (),
                    "index_source_layer_ids": (),
                    "engram_layer_ids": (),
                    "compress_ratios": [0],
                },
            )
            monkeypatch.setattr(ds41_weights.ModelConfig, "load", staticmethod(lambda _: fake_cfg))
            super().__init__(
                manifest,
                torch.device("cpu"),
                shard=shard,
                trellismx_source=None,
                tiered_packer=tiered_packer,
                dp_ep=dp_ep,
                ep_expert_layout="interleaved",
                ep_shadow_experts=ep_shadow_experts,
                ep_shadow_profile=ep_shadow_profile,
            )

        def load_linear_group(self, *args, **kwargs):
            return torch.zeros((4, 4), dtype=torch.bfloat16)

        def load_linear(self, *args, **kwargs):
            return torch.zeros((4, 4), dtype=torch.bfloat16)

        def load_attention_output(self, *args, **kwargs):
            return torch.zeros((4, 4), dtype=torch.bfloat16)

        def load_padded_tensor(self, *args, **kwargs):
            return torch.zeros((8,), dtype=torch.float32)

        def load_tensor(self, name, **kwargs):
            if name.endswith(".gate.bias"):
                return torch.zeros((total_experts if name.startswith("layers.") else 8,), dtype=torch.float32)
            return torch.zeros((4,), dtype=torch.bfloat16)

        def load_experts(self, prefixes, interval, *, scale_compression=..., layer=None, draft=False):
            self.recorded_expert_prefixes.append((draft, list(prefixes)))
            return SimpleNamespace(num_experts=len(prefixes), packed=torch.zeros((len(prefixes), 4)))

    shard0 = TensorParallelShard(0, world_size)

    # Loader rejects invalid shadow combinations cleanly.
    with pytest.raises(ValueError, match="requires dp_ep=True"):
        _StubLoader(shard=shard0, dp_ep=False, ep_shadow_experts=2)
    with pytest.raises(ValueError, match="requires ep_shadow_experts > 0"):
        _StubLoader(shard=shard0, dp_ep=True, ep_shadow_experts=0, ep_shadow_profile=str(profile_path))
    with pytest.raises(ValueError, match="without tiered offloading"):
        _StubLoader(shard=shard0, dp_ep=True, ep_shadow_experts=2, tiered_packer=object())

    loader = _StubLoader(shard=shard0, dp_ep=True, ep_shadow_experts=shadow_k, ep_shadow_profile=str(profile_path))
    main_layer = loader.load_layer(0, draft=False)
    draft_layer = loader.load_layer(0, draft=True)

    # Rank 0 owns interleaved [0, 4, 8, 12]; profile selects hottest remote experts 7 (100) and 10 (80).
    assert loader.recorded_expert_prefixes[0] == (
        False,
        [
            "layers.0.ffn.experts.0",
            "layers.0.ffn.experts.4",
            "layers.0.ffn.experts.8",
            "layers.0.ffn.experts.12",
            "layers.0.ffn.experts.7",
            "layers.0.ffn.experts.10",
        ],
    )
    assert main_layer.experts.experts.num_experts == local_experts + shadow_k
    shadow_t = main_layer.experts.shadow_local_expert_id
    assert isinstance(shadow_t, torch.Tensor)
    assert shadow_t.dtype == torch.int32
    assert shadow_t.shape == (total_experts,)
    assert int(shadow_t[7].item()) == local_experts
    assert int(shadow_t[10].item()) == local_experts + 1
    assert int(shadow_t[0].item()) == -1
    assert int(shadow_t[5].item()) == -1

    # Draft layer loads only native experts and keeps shadow_local_expert_id=None.
    assert loader.recorded_expert_prefixes[1] == (
        True,
        ["mtp.0.ffn.experts.0", "mtp.0.ffn.experts.4"],
    )
    assert draft_layer.experts.shadow_local_expert_id is None

    # ModelWeights.for_narrow clears shadow_local_expert_id while keeping shared experts zero-copy.
    wide_layer = ds41_weights.LayerWeights(
        attention={
            "q_b": torch.zeros((64, 4)),
            "output": torch.zeros((4, 4)),
            "sink": torch.zeros((64,), dtype=torch.float32),
        },
        experts=main_layer.experts,
        residual={"norm": torch.zeros((4,))},
        engram=None,
    )
    repack = ds41_weights.NarrowLayerRepacks(
        output=torch.zeros((4, 4)),
        shared=MLPWeights(torch.zeros((4, 4)), torch.zeros((4, 4))),
        engram_projection=None,
        q_b=torch.zeros((16, 4)),
    )
    model = ds41_weights.ModelWeights(
        config=SimpleNamespace(text={"hidden_size": 64}),
        shard=shard0,
        embedding=torch.zeros((4, 4)),
        norm=torch.zeros((4,)),
        head=torch.zeros((129280, 4)),
        layers=(wide_layer,),
        draft=None,
        allocated_bytes=0,
        narrow=ds41_weights.NarrowWeights(layers=(repack,), draft=None, head=torch.zeros((32320, 4))),
    )
    narrow = model.for_narrow(vocabulary_parallel_sampling=False)
    assert narrow.layers[0].experts.experts is main_layer.experts.experts
    assert narrow.layers[0].experts.shadow_local_expert_id is None

    # declare_weights exports shadow_local_expert_id cleanly.
    export_layer = ds41_weights.LayerWeights(
        attention={"q": torch.zeros((4,))},
        experts=ds41_weights.ExpertWeights(
            router=torch.zeros((4,)),
            correction=torch.zeros((4,)),
            experts={"packed": torch.zeros((4,))},
            shared=MLPWeights(torch.zeros((4,)), torch.zeros((4,))),
            shadow_local_expert_id=shadow_t,
        ),
        residual={"r": torch.zeros((4,))},
        engram=None,
    )
    export_model = ds41_weights.ModelWeights(
        config=None,
        shard=shard0,
        embedding=torch.zeros((4,)),
        norm=torch.zeros((4,)),
        head=torch.zeros((4,)),
        layers=(export_layer,),
        draft=None,
        allocated_bytes=0,
    )
    catalog = rebuild_weights_metadata(declare_weights(export_model, components=("embedding", "norm", "head", "draft")))
    names = {entry["name"]: entry["address"] for entry in catalog["tensors"]}
    assert names["weights.layers[0].experts.shadow_local_expert_id"] == shadow_t.data_ptr()
    # Rebuild annotation marks shadow_local_expert_id opaque when called.
    from ignition.preparation.rebuild_manifest import lookup_partition

    ds41_weights.annotate_partition(shadow_t, Opaque())
    assert isinstance(lookup_partition(shadow_t), Opaque)


@pytest.mark.parametrize("dp_ep_cp", [False, True])
def test_prepared_layer_forwards_shadow_map_to_dp_ep_tbo_and_cp_ep(
    monkeypatch: pytest.MonkeyPatch, dp_ep_cp: bool
) -> None:
    captured_a2a_kwargs: list[dict[str, object]] = []

    class _FakeEpRuntime:
        def __init__(self, *, local_experts: int = 4, world_size: int = 4):
            self.world_size = world_size
            self.local_experts = local_experts
            self.total_experts = world_size * local_experts
            self.max_local_tokens = 128
            self.device = torch.device("cpu")

    class _FakePreparedEpA2A:
        def __init__(self, runtime, **kwargs):
            captured_a2a_kwargs.append({"runtime": runtime, **kwargs})
            self.world_size = runtime.world_size
            self.max_local_tokens = kwargs["max_local_tokens"]
            self.max_ep_tokens = self.world_size * self.max_local_tokens
            self.ep_values = torch.zeros((self.max_ep_tokens, kwargs["hidden_size"]), dtype=torch.bfloat16)
            self.ep_scales = None
            self.uses_prequantized_scales = False
            self.ep_topk_ids = torch.zeros((self.max_ep_tokens, kwargs["topk"]), dtype=torch.int32)
            self.ep_topk_weights = torch.zeros((self.max_ep_tokens, kwargs["topk"]), dtype=torch.float32)
            self.shadow_local_expert_id = kwargs.get("shadow_local_expert_id")

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.plan = None
            self.kv_pack_cols = 512
            self.mode = "prefill"

        def functional(self, *args, **kwargs):
            return self

    monkeypatch.setattr(ds41_decoder, "PreparedEpAllToAll", _FakePreparedEpA2A)
    monkeypatch.setattr(ds41_decoder, "PreparedMHC", _StubOp)
    monkeypatch.setattr(ds41_decoder, "PreparedMHCPost", _StubOp)
    monkeypatch.setattr(ds41_decoder, "PreparedAttention", _StubOp)
    monkeypatch.setattr(ds41_decoder, "PreparedAllGather", _StubOp)
    monkeypatch.setattr(ds41_decoder, "UnquantizedProjection", _StubOp)
    monkeypatch.setattr(ds41_decoder, "PreparedRouter", _StubOp)
    monkeypatch.setattr(ds41_decoder, "PreparedRoutedExperts", _StubOp)
    monkeypatch.setattr(ds41_decoder, "PreparedMLP", _StubOp)
    monkeypatch.setattr(ds41_decoder, "ep_runtime_max_local_tokens", lambda rt: rt.max_local_tokens)
    monkeypatch.setattr(ds41_decoder, "ScratchArena", SimpleNamespace)

    tokens = 256 if dp_ep_cp else 1024
    scratch_rows = 64 if dp_ep_cp else tokens
    hidden = 64
    dev = torch.device("cpu")

    class _SliceableHC:
        def __init__(self, rows):
            self.normalized = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=dev)
            self.residual = torch.zeros((rows, 4, hidden), dtype=torch.bfloat16, device=dev)
            self.post = torch.zeros((rows, 4), dtype=torch.float32, device=dev)
            self.comb = torch.zeros((rows, 4, 4), dtype=torch.float32, device=dev)

        def rows(self, n):
            return _SliceableHC(n)

    class _SliceableRouter:
        def __init__(self, rows):
            self.ids = torch.zeros((rows, 2), dtype=torch.int32, device=dev)
            self.weights = torch.zeros((rows, 2), dtype=torch.float32, device=dev)

        def rows(self, n):
            return _SliceableRouter(n)

    class _SliceableShared:
        def __init__(self, rows):
            self.gate_up = torch.zeros((rows, 32), dtype=torch.bfloat16, device=dev)
            self.intermediate = torch.zeros((rows, 16), dtype=torch.bfloat16, device=dev)
            self.output = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=dev)

        def rows(self, n):
            return _SliceableShared(n)

    scratch = SimpleNamespace(
        residual=torch.zeros((scratch_rows, 4, hidden), dtype=torch.bfloat16, device=dev),
        attention_hc=_SliceableHC(scratch_rows),
        ffn_hc=_SliceableHC(scratch_rows),
        attention=SimpleNamespace(
            output=torch.zeros((scratch_rows, hidden), dtype=torch.bfloat16, device=dev),
            window_values=torch.zeros((scratch_rows, 512), dtype=torch.bfloat16, device=dev),
        ),
        attention_output=torch.zeros((scratch_rows, hidden), dtype=torch.bfloat16, device=dev),
        attn_mix=torch.zeros((scratch_rows, 4), dtype=torch.float32, device=dev),
        pre_mix=torch.zeros((scratch_rows, 4), dtype=torch.float32, device=dev),
        router_logits=torch.zeros((scratch_rows, 16), dtype=torch.bfloat16, device=dev),
        router=_SliceableRouter(scratch_rows),
        shared=_SliceableShared(scratch_rows),
        mlp_output=torch.zeros((scratch_rows, hidden), dtype=torch.bfloat16, device=dev),
        routed=torch.zeros((scratch_rows, hidden), dtype=torch.bfloat16, device=dev),
        mlp_partial=torch.zeros((scratch_rows, hidden), dtype=torch.bfloat16, device=dev),
    )
    metadata = SimpleNamespace(
        positions=torch.arange(tokens, dtype=torch.int32, device=dev),
        token_ids=torch.zeros((tokens,), dtype=torch.int64, device=dev),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32, device=dev),
    )
    pool = SimpleNamespace(
        config=SimpleNamespace(
            text={
                "rms_norm_eps": 1e-6,
                "hc_eps": 1e-6,
                "hc_sinkhorn_iters": 4,
                "scoring_func": "sqrtsoftplus",
                "norm_topk_prob": True,
                "routed_scaling_factor": 1.0,
                "swiglu_limit": 7.0,
            }
        )
    )
    shadow_map = torch.full((16,), -1, dtype=torch.int32, device=dev)
    shadow_map[7] = 4
    shadow_map[10] = 5

    def _make_weights(num_local: int):
        return SimpleNamespace(
            attention={"q_b": object(), "output": object(), "sink": torch.zeros((64,), dtype=torch.float32)},
            experts=ds41_weights.ExpertWeights(
                router=torch.zeros((16, hidden), dtype=torch.bfloat16),
                correction=torch.zeros((16,), dtype=torch.float32),
                experts=SimpleNamespace(num_experts=num_local),
                shared=MLPWeights(torch.zeros((32, hidden)), torch.zeros((hidden, 16))),
                vision_correction=None,
                shadow_local_expert_id=shadow_map,
            ),
            residual={
                "hc_attn_fn": torch.zeros((4,)),
                "hc_attn_base": torch.zeros((4,)),
                "hc_attn_scale": torch.zeros((4,)),
                "hc_ffn_fn": torch.zeros((4,)),
                "hc_ffn_base": torch.zeros((4,)),
                "hc_ffn_scale": torch.zeros((4,)),
                "attn_norm.weight": torch.zeros((hidden,)),
                "ffn_norm.weight": torch.zeros((hidden,)),
            },
            engram=None,
        )

    ep_rt = _FakeEpRuntime(local_experts=4, world_size=4)
    ep_rt_alt = _FakeEpRuntime(local_experts=4, world_size=4)
    if not dp_ep_cp:
        ep_rt.max_local_tokens = 512
        ep_rt_alt.max_local_tokens = 512
    kv_rt = SimpleNamespace(world_size=4, max_batch_size=160, heads_per_rank=1, query_head_dim=512)
    workspace = SimpleNamespace(overlap=True)
    shard = TensorParallelShard(0, 4)

    # Miswired expert weight count (<= runtime.local_experts) fails closed.
    with pytest.raises(ValueError, match="num_experts"):
        ds41_decoder.PreparedLayer(
            0,
            _make_weights(num_local=4),
            None,
            scratch,
            metadata,
            pool,
            None,
            shard=shard,
            mode="prefill",
            runtime=None,
            coordinator=None,
            session=None,
            name="layer0",
            workspace=workspace,
            carry=False,
            defer_post=False,
            dp_ep=True,
            ep_runtime=ep_rt,
            ep_runtime_alt=ep_rt_alt,
            dp_ep_prefill_tbo=True,
            encoder_only=dp_ep_cp,
            dp_ep_cp=dp_ep_cp,
            cp_world_size=4 if dp_ep_cp else 1,
            cp_rank=0,
            kv_runtime=kv_rt if dp_ep_cp else None,
            total_tokens=tokens if dp_ep_cp else None,
            examples={},
        )

    captured_a2a_kwargs.clear()
    layer = ds41_decoder.PreparedLayer(
        0,
        _make_weights(num_local=6),
        None,
        scratch,
        metadata,
        pool,
        None,
        shard=shard,
        mode="prefill",
        runtime=None,
        coordinator=None,
        session=None,
        name="layer0",
        workspace=workspace,
        carry=False,
        defer_post=False,
        dp_ep=True,
        ep_runtime=ep_rt,
        ep_runtime_alt=ep_rt_alt,
        dp_ep_prefill_tbo=True,
        encoder_only=dp_ep_cp,
        dp_ep_cp=dp_ep_cp,
        cp_world_size=4 if dp_ep_cp else 1,
        cp_rank=0,
        kv_runtime=kv_rt if dp_ep_cp else None,
        total_tokens=tokens if dp_ep_cp else None,
        examples={},
    )
    assert layer.ep_a2a is not None and layer.ep_a2a_alt is not None
    assert len(captured_a2a_kwargs) == 2
    assert captured_a2a_kwargs[0]["shadow_local_expert_id"] is shadow_map
    assert captured_a2a_kwargs[1]["shadow_local_expert_id"] is shadow_map


def test_bootstrap_validation_tuning_payload_and_qualifier_stripping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    (meta_dir / "config.json").write_text(json.dumps({"model_type": "deepseek_v4"}), encoding="utf-8")
    manifest = SimpleNamespace(shards=(SimpleNamespace(header_sha256="abc"),))
    shard = TensorParallelShard(0, 4)

    base_cfg = SimpleNamespace(
        dp_ep=True,
        ep_dispatch_codec="mxfp8",
        ep_combine_codec="bf16",
        prefill_ep_dispatch_codec="mxfp8",
        prefill_ep_combine_codec="bf16",
        ep_expert_layout="interleaved",
        ep_hetero_recv_tokens=0,
        dp_ep_narrow_max_fleet_concurrency=0,
        dp_ep_prefill_tbo=False,
        dp_ep_verify_tbo=False,
        dp_ep_coexec_prefill=False,
        dp_ep_cp_prefill=False,
        ep_shadow_experts=0,
        ep_shadow_profile=None,
        prefill_w4a4_mx=False,
        prefill_w4a4_mx_p1_only=False,
        native_dense_activations=False,
        expert_scale_compression=None,
        draft_head_quantization=None,
        markov_head_quantization=None,
        mla_compute_mode="auto",
        vocabulary_parallel_sampling=False,
        row_shard_prefill=False,
        row_shard_attention=False,
        interleaved_kv_pages=False,
    )
    base_payload = ds41_bootstrap._build_tuning_payload(
        meta_dir, manifest, shard, base_cfg, tmx_source=None, dfly_identity=None, weights=None
    )
    assert "ep_shadow_experts" not in base_payload

    bias_cfg = SimpleNamespace(**{**vars(base_cfg), "ep_shadow_experts": 8})
    bias_payload = ds41_bootstrap._build_tuning_payload(
        meta_dir, manifest, shard, bias_cfg, tmx_source=None, dfly_identity=None, weights=None
    )
    assert bias_payload["ep_shadow_experts"] == 8
    assert bias_payload["ep_shadow_selection"] == "router_correction_bias"
    assert "ep_shadow_profile_sha256" not in bias_payload

    profile_path = tmp_path / "shadow_prof.json"
    profile_bytes = b'{"counts": {}}'
    profile_path.write_bytes(profile_bytes)
    prof_cfg = SimpleNamespace(**{**vars(base_cfg), "ep_shadow_experts": 8, "ep_shadow_profile": str(profile_path)})
    prof_payload = ds41_bootstrap._build_tuning_payload(
        meta_dir, manifest, shard, prof_cfg, tmx_source=None, dfly_identity=None, weights=None
    )
    assert prof_payload["ep_shadow_experts"] == 8
    assert prof_payload["ep_shadow_profile_sha256"] == hashlib.sha256(profile_bytes).hexdigest()

    # PreparationConfig validation checks shadow support and bounds.
    monkeypatch.setattr(ds41_recipe.DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    monkeypatch.setattr(ds41_recipe.DeepSeek41Parameters, "_pcie_ep_supports_shadow", staticmethod(lambda: False))
    with pytest.raises(ValueError, match="shadow_local_expert_id support"):
        ds41_bootstrap.PreparationConfig(
            devices=(0, 1, 2, 3),
            parameters=ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=4),
        )

    monkeypatch.setattr(ds41_recipe.DeepSeek41Parameters, "_pcie_ep_supports_shadow", staticmethod(lambda: True))
    with pytest.raises(ValueError, match=r"ep_shadow_experts must be an integer in \[0, 64\]"):
        ds41_bootstrap.PreparationConfig(
            devices=(0, 1),
            parameters=ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=193),
        )
    bypass_params = ds41_recipe.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=64)
    object.__setattr__(bypass_params, "ep_shadow_experts", 65)
    with pytest.raises(ValueError, match=r"must be an integer in \[0, 64\]"):
        ds41_bootstrap.PreparationConfig(
            devices=(0, 1),
            parameters=bypass_params,
        )
    with pytest.raises(ValueError, match="does not exist"):
        ds41_bootstrap.PreparationConfig(
            devices=(0, 1, 2, 3),
            parameters=ds41_recipe.DeepSeek41Parameters(
                dp_ep=True, ep_shadow_experts=4, ep_shadow_profile=str(tmp_path / "nope.json")
            ),
        )
    ok_prep = ds41_bootstrap.PreparationConfig(
        devices=(0, 1, 2, 3),
        parameters=ds41_recipe.DeepSeek41Parameters(
            dp_ep=True, ep_shadow_experts=8, ep_shadow_profile=str(profile_path)
        ),
    )
    assert ok_prep.ep_shadow_experts == 8
    assert ok_prep.ep_shadow_profile == str(profile_path)

    # Qualifier preserves shadow flags on candidate runs and strips them on TP reference runs.
    raw_argv = [
        "--dp-ep",
        "--ep-shadow-experts", "8",
        "--ep-shadow-profile=/tmp/shadow.json",
        "--max-concurrency-per-rank", "16",
        "--context", "8192",
    ]
    cand_argv = qualifier_mod.build_model_subprocess_argv(
        raw_argv,
        role="candidate",
        gpus=("0", "1", "2", "3"),
        output_path=tmp_path / "cand.json",
        trace_path=tmp_path / "trace.json",
    )
    assert "--ep-shadow-experts" in cand_argv and "8" in cand_argv
    assert "--ep-shadow-profile=/tmp/shadow.json" in cand_argv

    ref_argv = qualifier_mod.build_model_subprocess_argv(
        raw_argv,
        role="reference",
        gpus=("0", "1", "2", "3"),
        output_path=tmp_path / "ref.json",
        trace_path=tmp_path / "trace.json",
    )
    assert "--ep-shadow-experts" not in ref_argv
    assert not any(tok.startswith("--ep-shadow-profile") for tok in ref_argv)
    assert "--max-concurrency" in ref_argv and "16" in ref_argv


def test_plan_layer_ep_shadow_normalized_frequencies_and_zero_selection_rejection() -> None:
    world_size, total_experts, local_experts = 4, 16, 4
    # Normalized-frequency counts profile in [0, 1] (all values < 1.0) must still select the
    # hottest remote experts instead of being dropped by an integer min_count=1 threshold.
    freqs = [0.0] * total_experts
    freqs[0] = 0.50  # Native to rank 0 (interleaved), must be skipped for rank 0.
    freqs[5] = 0.015
    freqs[10] = 0.008
    freqs[14] = 0.002
    slots, shadow_ids = ds41_weights.plan_layer_ep_shadow_experts(
        rank=0,
        world_size=world_size,
        total_experts=total_experts,
        num_shadow_experts=2,
        expert_layout="interleaved",
        profile_entry=("counts", freqs),
    )
    assert slots == (5, 10)
    assert shadow_ids[5] == local_experts
    assert shadow_ids[10] == local_experts + 1
    assert shadow_ids[0] == -1
    assert shadow_ids[14] == -1

    # All-zero counts profile fails closed rather than exporting an all-(-1) no-op map.
    with pytest.raises(ValueError, match="selected zero active remote experts"):
        ds41_weights.plan_layer_ep_shadow_experts(
            rank=0,
            world_size=world_size,
            total_experts=total_experts,
            num_shadow_experts=2,
            expert_layout="interleaved",
            profile_entry=("counts", [0.0] * total_experts),
        )

    # All-native counts profile on rank 0 fails closed for rank 0.
    only_rank0 = [1.0 if ge % world_size == 0 else 0.0 for ge in range(total_experts)]
    with pytest.raises(ValueError, match="selected zero active remote experts"):
        ds41_weights.plan_layer_ep_shadow_experts(
            rank=0,
            world_size=world_size,
            total_experts=total_experts,
            num_shadow_experts=2,
            expert_layout="interleaved",
            profile_entry=("counts", only_rank0),
        )

    # All-native expert_ids profile on rank 0 also fails closed.
    with pytest.raises(ValueError, match="selected zero active remote experts"):
        ds41_weights.plan_layer_ep_shadow_experts(
            rank=0,
            world_size=world_size,
            total_experts=total_experts,
            num_shadow_experts=2,
            expert_layout="interleaved",
            profile_entry=("expert_ids", (0, 4, 8)),
        )


def test_combined_four_breakthrough_export_cli_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse

    monkeypatch.setattr(ds41_recipe.DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    monkeypatch.setattr(ds41_recipe.DeepSeek41Parameters, "_pcie_ep_supports_shadow", staticmethod(lambda: True))
    monkeypatch.setattr(ds41_bootstrap, "_has_terminal_prefill_op", lambda: True)

    ctx = _fake_sm120_context(world_size=4)
    parser = argparse.ArgumentParser()
    ds41_recipe.RECIPE.parameters.add_arguments(parser, ctx)
    argv = [
        "--dp-ep",
        "--max-concurrency-per-rank", "256",
        "--prefill-chunk-size", "4096",
        "--ep-hetero-recv-tokens", "4096",
        "--dp-ep-narrow-max-fleet-concurrency", "32",
        "--dp-ep-prefill-tbo",
        "--dp-ep-coexec-prefill",
        "--dp-ep-cp-prefill",
        "--ep-shadow-experts", "4",
        "--speculative-schedule", "split",
        "--split-speculative-drafts", "5",
        "--sa-extension-depth", "10",
        "--speculative-token-capacity", "1536",
        "--packed-prefill",
        "--packed-grammar-mask",
    ]
    args = parser.parse_args(argv)
    params = ds41_recipe.RECIPE.parameters.resolve(args, None, "deepseek-v4.1-flash", ctx)
    params.validate(ctx)
    prep = ds41_bootstrap.PreparationConfig(devices=(0, 1, 2, 3), context=131072, parameters=params)

    manifest = {name: (scope, value) for name, scope, value in params.manifest_parameters(ctx)}
    assert manifest["dp_ep_coexec_prefill"] == (ParameterScope.DEPLOYMENT, True)
    assert manifest["dp_ep_cp_prefill"] == (ParameterScope.DEPLOYMENT, True)
    assert manifest["dp_ep_cp_group_sizes"] == (ParameterScope.DEPLOYMENT, [2, 4])
    assert manifest["ep_cp_prefill_max_tokens"] == (ParameterScope.DEPLOYMENT, 16384)
    assert manifest["ep_shadow_experts"] == (ParameterScope.TARGET_WEIGHT, 4)
    assert manifest["ep_shadow_selection"] == (ParameterScope.TARGET_WEIGHT, "router_correction_bias")
    assert manifest["sa_extension_depth"] == (ParameterScope.COMBINE, 10)
    assert prep.ep_slab_max_local_tokens == 2048
    assert prep.cp_prefill_catalog == {2: (4096, 8192), 4: (4096, 8192, 16384)}
    assert prep.ep_shadow_experts == 4
    assert prep.sa_extension_depth == 10
    assert (1, 16) in prep.wide_split_packed_speculative_shapes
    assert (128, 1536) in prep.wide_split_packed_speculative_shapes

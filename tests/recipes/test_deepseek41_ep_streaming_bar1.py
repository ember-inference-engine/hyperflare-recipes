# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and wiring tests for automatic SM120 streaming BAR1 on DeepSeek-V4.1 DP-EP."""

from types import SimpleNamespace

import pytest
import torch
from ignition.parameters import ParameterContext, ParameterScope

from hyperflare_recipes.components import collectives as coll_mod
from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_boot
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters


def test_create_ep_all_to_all_runtime_streaming_bar1_probe_and_forwarding(monkeypatch):
    """ep_all_to_all_supports_streaming_bar1 and create_ep_all_to_all_runtime forward and fail closed."""
    from b12x.comm import pcie

    # Real installed b12x.comm.pcie.EpAllToAll (up-flashinfer-lil#322) exposes streaming_bar1.
    assert coll_mod.ep_all_to_all_supports_streaming_bar1() is True

    calls: list[dict] = []

    class _StreamingEp:
        def __init__(self, group, device, *, streaming_bar1=None, **kw):
            calls.append({"streaming_bar1": streaming_bar1, **kw})

    monkeypatch.setattr(pcie, "EpAllToAll", _StreamingEp)
    assert coll_mod.ep_all_to_all_supports_streaming_bar1() is True

    base_kw = dict(
        max_local_tokens=128,
        hidden_size=5120,
        local_experts=96,
        topk=6,
        num_banks=2,
    )
    coll_mod.create_ep_all_to_all_runtime(None, "cuda:0", **base_kw, streaming_bar1=True)
    coll_mod.create_ep_all_to_all_runtime(None, "cuda:0", **base_kw, streaming_bar1=False)
    coll_mod.create_ep_all_to_all_runtime(None, "cuda:0", **base_kw)
    assert calls[0]["streaming_bar1"] is True
    assert calls[1]["streaming_bar1"] is False
    assert calls[2]["streaming_bar1"] is None

    # Legacy EpAllToAll lacking streaming_bar1: probe returns False, True fails closed, False/None omit it.
    legacy_calls: list[dict] = []

    class _LegacyEp:
        def __init__(
            self,
            group,
            device,
            *,
            max_local_tokens,
            hidden_size,
            local_experts,
            topk,
            dispatch_codec="mxfp8",
            combine_codec="bf16",
            expert_layout="interleaved",
            num_banks=2,
            ipc=None,
        ):
            legacy_calls.append({"max_local_tokens": max_local_tokens, "num_banks": num_banks})

    monkeypatch.setattr(pcie, "EpAllToAll", _LegacyEp)
    assert coll_mod.ep_all_to_all_supports_streaming_bar1() is False
    with pytest.raises(RuntimeError, match="ep_streaming_bar1 requires"):
        coll_mod.create_ep_all_to_all_runtime(None, "cuda:0", **base_kw, streaming_bar1=True)
    coll_mod.create_ep_all_to_all_runtime(None, "cuda:0", **base_kw, streaming_bar1=False)
    coll_mod.create_ep_all_to_all_runtime(None, "cuda:0", **base_kw)
    assert len(legacy_calls) == 2


def test_deepseek41_parameters_manifest_and_to_dict_ep_streaming_bar1(monkeypatch):
    """DeepSeek41Parameters emits ep_streaming_bar1=True under dp_ep when supported, never under TP."""
    ctx = ParameterContext(world_size=4, gpus=(SimpleNamespace(capability=(12, 0)),) * 4)

    monkeypatch.setattr(coll_mod, "ep_all_to_all_supports_streaming_bar1", lambda: True)
    tp_params = DeepSeek41Parameters(dp_ep=False)
    assert tp_params.effective_ep_streaming_bar1() is False
    assert "ep_streaming_bar1" not in {k for k, _, _ in tp_params.manifest_parameters(ctx)}
    assert "ep_streaming_bar1" not in tp_params.to_dict(ctx)

    dp_params = DeepSeek41Parameters(dp_ep=True)
    assert dp_params.effective_ep_streaming_bar1() is True
    manifest = {k: (s, v) for k, s, v in dp_params.manifest_parameters(ctx)}
    assert manifest["ep_streaming_bar1"] == (ParameterScope.DEPLOYMENT, True)
    assert dp_params.to_dict(ctx)["ep_streaming_bar1"] is True

    # On a legacy flashinfer build lacking streaming_bar1, omit ep_streaming_bar1 cleanly.
    monkeypatch.setattr(coll_mod, "ep_all_to_all_supports_streaming_bar1", lambda: False)
    assert dp_params.effective_ep_streaming_bar1() is False
    assert "ep_streaming_bar1" not in {k for k, _, _ in dp_params.manifest_parameters(ctx)}
    assert "ep_streaming_bar1" not in dp_params.to_dict(ctx)


def test_bootstrap_tuning_payload_and_draft_ep_collective_forward_streaming_bar1(monkeypatch, tmp_path):
    """_build_tuning_payload isolates streaming_bar1 cache keys and _create_draft_ep_collective forwards it."""
    (tmp_path / "config.json").write_text("{}")
    manifest = SimpleNamespace(
        metadata_path=tmp_path,
        shards=(),
        checkpoint=SimpleNamespace(model_id="ds41", revision="rev", files=()),
        config={},
    )
    shard = SimpleNamespace(rank=0, world_size=4)
    base_cfg_kw = dict(
        dp_ep=True,
        ep_dispatch_codec="mxfp8",
        ep_combine_codec="bf16",
        ep_expert_layout="interleaved",
        ep_hetero_recv_tokens=0,
        dp_ep_narrow_max_fleet_concurrency=0,
        dp_ep_prefill_tbo=False,
        dp_ep_verify_tbo=False,
        dp_ep_coexec_prefill=False,
        dp_ep_cp_prefill=False,
        ep_shadow_experts=0,
        prefill_ep_dispatch_codec="mxfp8",
        prefill_ep_combine_codec="bf16",
        prefill_w4a4_mx=False,
        dspark=False,
        is_dfly2=False,
        batch_capacities=(1,),
        prefill_capacities=(256,),
        packed_prefill_shapes=(),
        speculative_shapes=(),
        packed_speculative_shapes=(),
        speculative_widths=(1,),
        draft_tokens=0,
        context=4096,
        request_capacity=1,
        prefill_chunk_size=256,
        vocabulary_parallel_sampling=False,
        vocabulary_top_k=None,
        row_shard_prefill=False,
        stream_overlap=True,
        native_dense_activations=False,
        language_model_only=False,
        interleaved_kv_pages=False,
        expert_scale_compression="none",
        draft_head_quantization="bf16",
        draft_body_quantization="bf16",
        proposal_probabilities_dtype="bf16",
        speculative_schedule="fused",
        split_speculative_drafts=0,
        sa_extension_depth=0,
        packed_grammar_mask=False,
    )

    p_on = ds_boot._build_tuning_payload(
        tmp_path, manifest, shard, SimpleNamespace(ep_streaming_bar1=True, **base_cfg_kw)
    )
    p_off = ds_boot._build_tuning_payload(
        tmp_path, manifest, shard, SimpleNamespace(ep_streaming_bar1=False, **base_cfg_kw)
    )
    assert p_on["ep_streaming_bar1"] is True
    assert "ep_streaming_bar1" not in p_off

    # PreparationConfig.ep_streaming_bar1 tracks capability automatically.
    monkeypatch.setattr(coll_mod, "ep_all_to_all_supports_streaming_bar1", lambda: True)
    prep_dp = ds_boot.PreparationConfig(parameters=DeepSeek41Parameters(dp_ep=True), devices=(0, 1, 2, 3))
    prep_tp = ds_boot.PreparationConfig(parameters=DeepSeek41Parameters(dp_ep=False), devices=(0, 1, 2, 3))
    assert prep_dp.ep_streaming_bar1 is True
    assert prep_tp.ep_streaming_bar1 is False

    # _create_draft_ep_collective forwards streaming_bar1=True iff config.ep_streaming_bar1 is True.
    seen_draft_kw: list[dict] = []
    monkeypatch.setattr(ds_boot, "ep_all_to_all_supports_alias", lambda: True)
    monkeypatch.setattr(
        ds_boot,
        "create_ep_all_to_all_runtime",
        lambda *a, **kw: seen_draft_kw.append(kw) or SimpleNamespace(is_aliased=True, slab_bytes=0),
    )
    weights = SimpleNamespace(
        draft=object(),
        config=SimpleNamespace(
            text={"hidden_size": 5120, "num_experts_per_tok": 6},
            draft=SimpleNamespace(experts=64, top_k=2),
        ),
    )
    owner = SimpleNamespace(is_aliased=False, slab_bytes=1024)
    draft_cfg_on = SimpleNamespace(
        dp_ep=True,
        dspark=True,
        draft_tokens=5,
        is_dfly2=False,
        request_capacity=16,
        draft_ep_max_local_tokens=64,
        ep_dispatch_codec="mxfp8",
        ep_combine_codec="bf16",
        ep_expert_layout="interleaved",
        ep_streaming_bar1=True,
    )
    draft_cfg_off = SimpleNamespace(**{**vars(draft_cfg_on), "ep_streaming_bar1": False})
    ds_boot._create_draft_ep_collective(
        None, "cuda:0", config=draft_cfg_on, weights=weights, shard=shard,
        ep_collective=owner, ep_max_local=256, peer_storage=None,
    )
    ds_boot._create_draft_ep_collective(
        None, "cuda:0", config=draft_cfg_off, weights=weights, shard=shard,
        ep_collective=owner, ep_max_local=256, peer_storage=None,
    )
    assert seen_draft_kw[0]["streaming_bar1"] is True
    assert "streaming_bar1" not in seen_draft_kw[1]


def test_prepare_rank_forwards_streaming_bar1_to_all_dp_ep_runtimes(monkeypatch, tmp_path):
    """prepare_rank passes streaming_bar1=True to primary, TBO, prefill-alias, and draft EP runtimes."""
    import contextlib
    from ignition.parameters import SpeculationParameters

    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(coll_mod, "ep_all_to_all_supports_streaming_bar1", lambda: True)
    monkeypatch.setattr(ds_boot, "ep_all_to_all_supports_alias", lambda: True)

    class _StopAfterEp(RuntimeError):
        pass

    created_ep_calls: list[dict] = []

    def _rec_ep(*args, **kwargs):
        created_ep_calls.append(kwargs)
        return SimpleNamespace(
            is_aliased=kwargs.get("alias_from") is not None,
            slab_bytes=0,
            streaming_bar1=kwargs.get("streaming_bar1"),
        )

    class _FakeTiered:
        packer = None
        shares_resident_slabs = False

        @classmethod
        def configure(cls, *a, **kw):
            return cls()

        def bind_weights(self, *a, **kw):
            pass

        def identity_fields(self):
            raise _StopAfterEp()

    fake_weights = SimpleNamespace(
        allocated_bytes=0,
        draft=object(),
        steering=None,
        config=SimpleNamespace(
            text={"hidden_size": 5120, "n_routed_experts": 384, "num_experts_per_tok": 6},
            draft=SimpleNamespace(experts=64, top_k=2),
            decoder_start=0,
            vision=None,
        ),
    )
    cpu = torch.device("cpu")
    monkeypatch.setattr(ds_boot.torch, "device", lambda *a, **kw: cpu)
    monkeypatch.setattr(ds_boot.torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(ds_boot.torch.cuda, "Stream", lambda device=None: object())
    monkeypatch.setattr(ds_boot.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(ds_boot.torch.cuda, "memory_allocated", lambda dev=None: 0)
    monkeypatch.setattr(
        ds_boot,
        "inspect_indexed_checkpoint",
        lambda snap: SimpleNamespace(metadata_path=tmp_path, snapshot=tmp_path, shards=()),
    )
    monkeypatch.setattr("hyperflare_recipes.components.model.validate_max_position_embeddings", lambda *a, **kw: None)
    monkeypatch.setattr("hyperflare_recipes.components.tiered_moe_offload.TieredMoeAttachment", _FakeTiered)
    monkeypatch.setattr("hyperflare_recipes.recipes.deepseek41.trellismx.resolve_trellismx_source", lambda *a, **kw: None)
    monkeypatch.setattr("hyperflare_recipes.recipes.deepseek41.trellismx.trellismx_predictor_model_tag", lambda src: None)
    monkeypatch.setattr(ds_boot, "ModelWeights", SimpleNamespace(load=lambda *a, **kw: fake_weights))
    monkeypatch.setattr(ds_boot, "annotate_deepseek41_weights", lambda *a, **kw: None)
    monkeypatch.setattr(ds_boot, "release_unused", lambda: None)
    monkeypatch.setattr(ds_boot, "Tables", SimpleNamespace(prepare=lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(ds_boot, "continuation_layout", lambda *a, **kw: SimpleNamespace(snapshot_capacity=lambda b: 4, row_bytes=1024))
    monkeypatch.setattr(ds_boot, "page_bytes", lambda *a, **kw: 4096)
    monkeypatch.setattr(ds_boot, "virtual_device_memory", lambda *a, **kw: 1 << 36)
    monkeypatch.setattr(ds_boot, "ContinuationPool", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(ds_boot, "DeviceRequestState", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(ds_boot, "BatchInputs", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(ds_boot, "AdmissionBuffers", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(ds_boot, "StateCommands", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(ds_boot, "CompletionOutputs", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(ds_boot, "_collective_runtimes", lambda *a, **kw: (None,) * 5)
    monkeypatch.setattr(ds_boot, "_kv_gather_runtime", lambda *a, **kw: None)
    monkeypatch.setattr(ds_boot, "_cp_kv_gather_runtimes", lambda *a, **kw: {})
    monkeypatch.setattr(ds_boot, "_context_gather_runtime", lambda *a, **kw: None)
    monkeypatch.setattr(ds_boot, "_has_terminal_prefill_op", lambda: False)
    monkeypatch.setattr(ds_boot, "create_ep_all_to_all_runtime", _rec_ep)
    monkeypatch.setattr(ds_boot, "replace", lambda obj, **kw: obj)
    monkeypatch.setattr(ds_boot, "_narrow_collective_runtimes", lambda *a, **kw: (_ for _ in ()).throw(_StopAfterEp()))
    monkeypatch.setattr(ds_boot, "RecordedPreparationSession", lambda *a, **kw: (_ for _ in ()).throw(_StopAfterEp()))

    params = DeepSeek41Parameters(
        dp_ep=True,
        dp_ep_prefill_tbo=True,
        prefill_w4a4_mx=True,
        prefill_ep_dispatch_codec="mxfp4",
        prefill_ep_combine_codec="mxfp8",
        prefill_chunk=4096,
        ep_hetero_recv_tokens=8192,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=5,
            packed_verification=True,
            draft_prefix_selection="gpu",
            token_capacity=1536,
        ),
    )
    cfg = ds_boot.PreparationConfig(parameters=params, devices=(0, 1, 2, 3))
    core_storage = SimpleNamespace(
        transient=lambda **kw: contextlib.nullcontext(),
        peer_storage=SimpleNamespace(owned={}),
        host_allocate=lambda *a, **kw: SimpleNamespace(device_view=torch.zeros(1), host_view=torch.zeros(1)),
    )
    with pytest.raises(_StopAfterEp):
        ds_boot.prepare_rank(tmp_path, cfg, rank=0, group=None, core_storage=core_storage)

    # Prefill-only TBO (`dp_ep_prefill_tbo=True, dp_ep_verify_tbo=False`) skips the unused
    # base-codec TBO alt runtime so prefill owns its narrower alt channel directly (`alias_from=None`),
    # yielding 4 EP runtimes (primary base, primary prefill alias, dedicated prefill TBO alt, draft)
    # — all created with streaming_bar1=True.
    assert len(created_ep_calls) == 4
    assert all(call.get("streaming_bar1") is True for call in created_ep_calls)
    assert created_ep_calls[1].get("alias_from") is not None
    assert created_ep_calls[2].get("alias_from") is None
    assert created_ep_calls[2].get("dispatch_codec") == "mxfp4"
    assert created_ep_calls[2].get("combine_codec") == "mxfp8"

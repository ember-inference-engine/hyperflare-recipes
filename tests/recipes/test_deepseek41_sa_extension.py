# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and wiring tests for DeepSeek V4.1 opt-in --sa-extension-depth."""

from types import SimpleNamespace

import pytest
import torch
from ignition.parameters import ParameterContext, SpeculationParameters

import hyperflare_recipes.components.packed_speculation as packed_spec_mod
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _allocate_shared_split_buffers,
    _prepare_speculation_catalog,
    _sa_extended_split_packed_shapes,
    _speculative_packed_graph_count,
)
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from qualify.deepseek41_dp_ep import _DP_EP_VALUE_FLAGS


@pytest.fixture(autouse=True)
def _mock_pcie_ep_available(monkeypatch):
    monkeypatch.setattr(
        DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True)
    )


def _make_dp_ep_params(**overrides) -> DeepSeek41Parameters:
    spec = overrides.pop(
        "speculation",
        SpeculationParameters(
            method="dspark",
            draft_tokens=7,
            max_draft_tokens=7,
            packed_verification=True,
            draft_prefix_selection="gpu",
            token_capacity=1024,
            graph_budget=64,
        ),
    )
    base = {
        "dp_ep": True,
        "max_concurrency": 64,
        "speculation": spec,
        "speculative_schedule": "split",
        "split_speculative_drafts": 5,
        "sa_extension_depth": 10,
    }
    base.update(overrides)
    return DeepSeek41Parameters(**base)


def test_sa_extension_depth_parameter_validation_and_manifest():
    """--sa-extension-depth fails closed on invalid combinations and stays absent
    from manifest/to_dict when 0.
    """
    # Default 0 omits sa_extension_depth from manifest_parameters and to_dict.
    default_params = _make_dp_ep_params(sa_extension_depth=0)
    ctx = ParameterContext(world_size=4)
    default_manifest_keys = {name for name, _, _ in default_params.manifest_parameters(ctx)}
    assert "sa_extension_depth" not in default_manifest_keys
    assert "sa_extension_depth" not in default_params.to_dict(ctx)

    # Positive opt-in emits sa_extension_depth cleanly and widens exported_speculative_widths.
    params = _make_dp_ep_params(split_speculative_drafts=5, sa_extension_depth=10)
    manifest_map = {name: val for name, _, val in params.manifest_parameters(ctx)}
    assert manifest_map["sa_extension_depth"] == 10
    assert params.to_dict(ctx)["sa_extension_depth"] == 10
    assert "--sa-extension-depth" in _DP_EP_VALUE_FLAGS

    cfg = PreparationConfig(parameters=params, devices=(0, 1, 2, 3))
    assert cfg.sa_extension_depth == 10
    assert cfg.exported_speculative_widths == (1, 2, 3, 4, 5, 6, 16)
    assert cfg.completion_token_capacity == 16

    # Reject negative / non-int, missing --dp-ep, fused schedule, or total drafts > 15.
    with pytest.raises(ValueError, match="non-negative integer"):
        _make_dp_ep_params(sa_extension_depth=-1)
    with pytest.raises(ValueError, match="requires --dp-ep"):
        _make_dp_ep_params(dp_ep=False, sa_extension_depth=4)
    with pytest.raises(ValueError, match="split or both"):
        _make_dp_ep_params(speculative_schedule="fused", split_speculative_drafts=0, sa_extension_depth=4)
    with pytest.raises(ValueError, match="maximum total draft depth 15"):
        _make_dp_ep_params(split_speculative_drafts=6, sa_extension_depth=10)


def test_allocate_shared_split_buffers_stages_sa_and_host_drafts():
    """_allocate_shared_split_buffers allocates sa_extension_drafts/lengths and
    host-visible packed_grammar_drafts even when --packed-grammar-mask is off,
    with zero extra DraftProbs allocations.
    """
    params = _make_dp_ep_params(
        max_concurrency=16,
        split_speculative_drafts=5,
        sa_extension_depth=10,
        packed_grammar_mask=False,
    )
    cfg = PreparationConfig(parameters=params, devices=(0, 1, 2, 3))
    requests = SimpleNamespace(vocab_size=128)
    buffers: dict = {}
    host_allocs: list[tuple[str, tuple[int, ...], torch.dtype]] = []

    def _host_alloc(name, shape, dtype):
        host_allocs.append((name, tuple(shape), dtype))
        return SimpleNamespace(device_view=torch.zeros(shape, dtype=dtype))

    shared = _allocate_shared_split_buffers(
        cfg,
        all_packed=((16, 96), (8, 48)),
        requests=requests,
        host_allocate=_host_alloc,
        buffers=buffers,
        device=torch.device("cpu"),
    )
    assert shared.grammar_drafts is not None
    assert tuple(shared.grammar_drafts.shape) == (16, 5)
    assert shared.grammar_mask is None
    assert shared.sa_extension_drafts is not None
    assert tuple(shared.sa_extension_drafts.shape) == (16, 10)
    assert (shared.sa_extension_drafts == -1).all().item()
    assert shared.sa_extension_lengths is not None
    assert tuple(shared.sa_extension_lengths.shape) == (16,)
    assert (shared.sa_extension_lengths == 0).all().item()
    assert "packed_grammar_drafts" in buffers
    assert "sa_extension_drafts" in buffers
    assert "sa_extension_lengths" in buffers
    assert any(r is shared.sa_extension_drafts for r in shared.device_resources)
    assert any(r is shared.sa_extension_lengths for r in shared.device_resources)

    # With --packed-grammar-mask enabled alongside --sa-extension-depth, grammar_mask
    # covers full verify_width = logical_width + sa_ext_d = 16 columns.
    params_masked = _make_dp_ep_params(
        max_concurrency=16,
        split_speculative_drafts=5,
        sa_extension_depth=10,
        packed_grammar_mask=True,
    )
    cfg_masked = PreparationConfig(parameters=params_masked, devices=(0, 1, 2, 3))
    buffers_masked: dict = {}
    shared_masked = _allocate_shared_split_buffers(
        cfg_masked,
        all_packed=((16, 96),),
        requests=requests,
        host_allocate=_host_alloc,
        buffers=buffers_masked,
        device=torch.device("cpu"),
    )
    assert tuple(shared_masked.grammar_mask.shape) == (16, 16, 4)


def test_prepare_speculation_catalog_wires_sa_extension_with_zero_extra_draft_probs(monkeypatch):
    """_prepare_speculation_catalog constructs split target rounds with
    probabilistic_drafts=split_drafts, wires sa_extension_drafts/lengths into
    PreparedSplitVerifyRound, keeps SplitProposalStorage.probabilities and
    draft_tile_masses at split_drafts columns across both Wide full-vocabulary
    and Narrow vocabulary-parallel catalogs.
    """
    params = _make_dp_ep_params(
        max_concurrency=8,
        split_speculative_drafts=5,
        sa_extension_depth=10,
        packed_grammar_mask=False,
    )
    cfg = PreparationConfig(parameters=params, devices=(0, 1, 2, 3))
    vocab = 32

    created_targets = []
    created_verifiers = []
    created_proposals = []
    added_graphs = []

    class _StubRound:
        def __init__(self, speculation, batch, width, name, **kwargs):
            self.owner = speculation
            self.batch = batch
            self.width = width
            self.name = name
            self.kwargs = kwargs
            self.proposal_only = kwargs.get("proposal_only", False)
            self.vocabulary_parallel = getattr(speculation, "vocabulary_parallel_sampling", False)
            self.probabilistic_drafts = kwargs.get("probabilistic_drafts", width - 1)
            self.probability_shape = (batch, self.probabilistic_drafts, vocab)
            self.probability_dtype = torch.float32
            self.probability_scale_shape = None
            self.draft_mass_shape = (batch, self.probabilistic_drafts, 1)
            self.validator = None
            self.selector = None
            self.draft = None
            if not self.proposal_only and width > 1:
                created_targets.append(self)

        def prepare(self):
            return self

    class _StubPropRound:
        def __init__(self, source, prefix_limits, confidence, storage, *, name, packed_grammar_drafts=None):
            self.name = name
            self.packed_grammar_drafts = packed_grammar_drafts
            created_proposals.append(self)

    class _StubVerifyRound:
        def __init__(
            self,
            target,
            prefix_limits,
            storage,
            *,
            proposal_width,
            name,
            sa_extension_drafts=None,
            sa_extension_lengths=None,
        ):
            self.target = target
            self.storage = storage
            self.proposal_width = proposal_width
            self.name = name
            self.sa_extension_drafts = sa_extension_drafts
            self.sa_extension_lengths = sa_extension_lengths
            created_verifiers.append(self)

    import hyperflare_recipes.components.parallel_draft as parallel_draft_mod

    monkeypatch.setattr(parallel_draft_mod, "PreparedParallelDraftRound", _StubRound)
    monkeypatch.setattr(packed_spec_mod, "PreparedSplitProposalRound", _StubPropRound)
    monkeypatch.setattr(packed_spec_mod, "PreparedSplitVerifyRound", _StubVerifyRound)

    def _add(name, forward, kind, batch, width, inputs, **meta):
        added_graphs.append((name, batch, width, tuple(inputs), meta))

    def _host_alloc(name, shape, dtype):
        return SimpleNamespace(device_view=torch.zeros(shape, dtype=dtype))

    buffers: dict = {}
    requests = SimpleNamespace(vocab_size=vocab)
    shared = _allocate_shared_split_buffers(
        cfg,
        all_packed=((8, 48),),
        requests=requests,
        host_allocate=_host_alloc,
        buffers=buffers,
        device=torch.device("cpu"),
    )

    # 1. Wide DP-EP full-vocabulary catalog receives SA extension (+10 -> width 16).
    wide_spec = SimpleNamespace(vocabulary_parallel_sampling=False, block_scaled_probabilities=False)
    _prepare_speculation_catalog(
        cfg,
        wide_spec,
        add=_add,
        forward_inputs=("query_lengths", "page_tables"),
        device=torch.device("cpu"),
        shared_buffers=shared,
        speculative_shapes=((8, 1),),
        packed_speculative_shapes=((8, 48),),
    )
    assert len(created_targets) == 1
    assert created_targets[0].width == 16
    assert created_targets[0].probabilistic_drafts == 5
    assert created_targets[0].kwargs["reported_verification_width"] == 16
    assert len(created_verifiers) == 1
    assert created_verifiers[0].proposal_width == 6
    assert tuple(created_verifiers[0].storage.probabilities.shape) == (8, 5, vocab)
    assert created_verifiers[0].sa_extension_drafts is not None
    assert tuple(created_verifiers[0].sa_extension_drafts.shape) == (8, 10)
    assert created_proposals[0].packed_grammar_drafts is not None
    verify_entries = [g for g in added_graphs if "packed-verify" in g[0]]
    assert len(verify_entries) == 1
    v_name, v_batch, v_width, v_inputs, v_meta = verify_entries[0]
    assert v_name == "packed-verify8x16-drafts5-tokens48"
    assert v_batch == 8 and v_width == 16
    assert "sa_extension_drafts" in v_inputs
    assert "sa_extension_lengths" in v_inputs
    assert v_meta["draft_tokens"] == 5

    # 2. Vocab-parallel Narrow catalog also receives SA extension (+10 -> width 16)
    # with zero extra DraftProbs or draft_tile_masses columns.
    created_targets.clear()
    created_verifiers.clear()
    created_proposals.clear()
    added_graphs.clear()
    narrow_spec = SimpleNamespace(vocabulary_parallel_sampling=True, block_scaled_probabilities=False)
    _prepare_speculation_catalog(
        cfg,
        narrow_spec,
        add=_add,
        forward_inputs=("query_lengths", "page_tables"),
        device=torch.device("cpu"),
        shared_buffers=shared,
        speculative_shapes=((8, 1),),
        packed_speculative_shapes=((8, 48),),
        name_prefix="narrow-",
    )
    assert len(created_targets) == 1
    assert created_targets[0].width == 16
    assert created_targets[0].probabilistic_drafts == 5
    assert created_targets[0].kwargs["reported_verification_width"] == 16
    assert len(created_verifiers) == 1
    assert created_verifiers[0].proposal_width == 6
    assert tuple(created_verifiers[0].storage.probabilities.shape) == (8, 5, vocab)
    assert tuple(created_verifiers[0].storage.tile_masses.shape) == (8, 5, 1)
    assert created_verifiers[0].sa_extension_drafts is not None
    assert tuple(created_verifiers[0].sa_extension_drafts.shape) == (8, 10)
    assert created_proposals[0].packed_grammar_drafts is not None
    narrow_verify = next(g for g in added_graphs if "packed-verify" in g[0])
    assert narrow_verify[0] == "narrow-packed-verify8x16-drafts5-tokens48"
    assert narrow_verify[1] == 8 and narrow_verify[2] == 16
    assert "sa_extension_drafts" in narrow_verify[3]
    assert "sa_extension_lengths" in narrow_verify[3]
    assert narrow_verify[4]["draft_tokens"] == 5


def test_sa_extended_split_packed_shapes_and_graph_count_contract():
    """Bandwidth-bound low batches receive an SA-extended packed rung up to
    min(batch * verify_width, token_cap) with zero decode_tokens inflation at
    C1024, while single-stream max_active=1 lifts decode_tokens to verify_width.
    """
    # 1. C1024 per-rank max_active=256 with token_capacity=512: low batches gain
    # (1, 16), (2, 32), (4, 64), (8, 128), (16, 256), (32, 512) inside existing cap=512.
    params_base = _make_dp_ep_params(
        max_concurrency=256,
        speculation=SpeculationParameters(
            method="dspark",
            draft_tokens=5,
            max_draft_tokens=5,
            packed_verification=True,
            draft_prefix_selection="gpu",
            token_capacity=512,
            graph_budget=64,
        ),
        speculative_schedule="split",
        split_speculative_drafts=5,
        sa_extension_depth=0,
    )
    params_sa = _make_dp_ep_params(
        max_concurrency=256,
        speculation=SpeculationParameters(
            method="dspark",
            draft_tokens=5,
            max_draft_tokens=5,
            packed_verification=True,
            draft_prefix_selection="gpu",
            token_capacity=512,
            graph_budget=64,
        ),
        speculative_schedule="split",
        split_speculative_drafts=5,
        sa_extension_depth=10,
    )
    cfg_base = PreparationConfig(parameters=params_base, devices=(0, 1, 2, 3))
    cfg_sa = PreparationConfig(parameters=params_sa, devices=(0, 1, 2, 3))

    assert cfg_sa.decode_tokens == cfg_base.decode_tokens
    sa_shapes = set(cfg_sa.wide_split_packed_speculative_shapes)
    base_shapes = set(cfg_base.wide_split_packed_speculative_shapes)
    assert base_shapes.issubset(sa_shapes)
    for expected in (
        (1, 16),
        (2, 32),
        (4, 40),
        (4, 64),
        (6, 64),
        (6, 96),
        (8, 80),
        (8, 128),
        (16, 160),
        (16, 256),
        (16, 128),
        (32, 320),
        (32, 512),
        (32, 256),
        (64, 512),
        (8, 64),
    ):
        assert expected in sa_shapes
    # Tiny B=1 (6 -> 16) and B=2 (12 -> 32) spans stay single-step without extra graphs.
    assert sorted(p for b, p in sa_shapes - base_shapes if b == 1) == [16]
    assert sorted(p for b, p in sa_shapes - base_shapes if b == 2) == [32]
    # Every batch stays within the 12-rung lockstep split verifier limit.
    sa_by_batch: dict[int, list[int]] = {}
    for b, p in sorted(sa_shapes):
        sa_by_batch.setdefault(b, []).append(p)
    assert max(len(rungs) for rungs in sa_by_batch.values()) <= 12
    assert max(t for _, t in sa_shapes) <= cfg_base.decode_tokens
    assert cfg_sa.emitted_packed_speculative_shapes == cfg_sa.wide_split_packed_speculative_shapes

    # High-capacity B=64 (384 -> 1024) gains an intermediate tile-aligned midpoint (624),
    # while B=128 (768 -> 1024, 1.33x <= 2x) adds only its top rung, and a batch already at
    # 11 base rungs adds only its top rung to stay within the 12-rung limit.
    high_cap_base = (
        (64, 192),
        (64, 256),
        (64, 384),
        (128, 384),
        (128, 512),
        (128, 768),
    )
    high_cap_sa = _sa_extended_split_packed_shapes(
        high_cap_base, split_draft_tokens=5, sa_extension_depth=10, max_token_capacity=1024
    )
    assert sorted(set(high_cap_sa) - set(high_cap_base)) == [
        (64, 624),
        (64, 1024),
        (128, 1024),
    ]
    eleven_base = tuple((32, p) for p in (48, 56, 64, 72, 80, 96, 112, 128, 144, 160, 192))
    eleven_sa = _sa_extended_split_packed_shapes(
        eleven_base, split_draft_tokens=5, sa_extension_depth=10, max_token_capacity=512
    )
    assert len(eleven_sa) == 12
    assert set(eleven_sa) - set(eleven_base) == {(32, 512)}

    # Exact graph count matches added SA rungs.
    base_count = _speculative_packed_graph_count(
        cfg_base.packed_speculative_shapes,
        cfg_base.speculative_schedule,
        split_shapes=cfg_base.wide_split_packed_speculative_shapes,
    )
    sa_count = _speculative_packed_graph_count(
        cfg_sa.packed_speculative_shapes,
        cfg_sa.speculative_schedule,
        split_shapes=cfg_sa.wide_split_packed_speculative_shapes,
    )
    assert sa_count - base_count == len(sa_shapes - base_shapes)

    # 2. Single-stream max_active=1 lifts decode_tokens to verify_width=16 cleanly.
    params_b1 = _make_dp_ep_params(
        max_concurrency=1,
        speculation=SpeculationParameters(
            method="dspark",
            draft_tokens=5,
            max_draft_tokens=5,
            packed_verification=True,
            draft_prefix_selection="gpu",
            token_capacity=None,
            graph_budget=16,
        ),
        speculative_schedule="split",
        split_speculative_drafts=5,
        sa_extension_depth=10,
    )
    cfg_b1 = PreparationConfig(parameters=params_b1, devices=(0, 1, 2, 3))
    assert (1, 16) in cfg_b1.wide_split_packed_speculative_shapes
    assert cfg_b1.decode_tokens == 16
    _, env_decode_tokens, _ = params_b1._ep_token_envelopes(world_size=4)
    assert env_decode_tokens == 16

    # 3. Zero extension depth is identity.
    sample = ((1, 6), (2, 12))
    assert (
        _sa_extended_split_packed_shapes(
            sample, split_draft_tokens=5, sa_extension_depth=0, max_token_capacity=12
        )
        == sample
    )

    # 4. adjust_weights_bytes adds only tiny SA int32 buffers when unmasked (+11 KiB at B=256, E=10)
    # and accounts for widened packed_grammar_mask when masked.
    ctx = ParameterContext(world_size=4)
    w_base = params_base.adjust_weights_bytes(0, ctx)
    w_sa = params_sa.adjust_weights_bytes(0, ctx)
    assert 0 < (w_sa - w_base) <= 16_384  # <= 16 KiB (0 B DraftProbs delta)
    params_sa_masked = _make_dp_ep_params(
        max_concurrency=256,
        speculation=params_sa.speculation,
        speculative_schedule="split",
        split_speculative_drafts=5,
        sa_extension_depth=10,
        packed_grammar_mask=True,
    )
    params_base_masked = _make_dp_ep_params(
        max_concurrency=256,
        speculation=params_base.speculation,
        speculative_schedule="split",
        split_speculative_drafts=5,
        sa_extension_depth=0,
        packed_grammar_mask=True,
    )
    w_mask_delta = params_sa_masked.adjust_weights_bytes(0, ctx) - params_base_masked.adjust_weights_bytes(0, ctx)
    assert w_mask_delta > (w_sa - w_base)


def test_narrow_sa_extension_sizing_collectives_and_memory_report(monkeypatch):
    """Dual-catalog Narrow TP4 receives SA-extended verify rungs (1,16)..(32,512), widens VP
    sampling_runtime columns from 64*world to 128*world, preserves Narrow PCIe AR slab size,
    and keeps narrow_packed_graph_count, memory_report, and collective bytes in exact sync.
    """
    import hyperflare_recipes.recipes.deepseek41.bootstrap as bootstrap_mod
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        _narrow_collective_runtimes,
        _speculative_memory_report,
    )
    from hyperflare_recipes.recipes.deepseek41.config import (
        dp_ep_narrow_collective_bytes,
        vocabulary_verification_summary_columns,
    )

    assert vocabulary_verification_summary_columns(1, 4) == 64 * 4
    assert vocabulary_verification_summary_columns(6, 4) == 64 * 4
    assert vocabulary_verification_summary_columns(8, 4) == 64 * 4
    assert vocabulary_verification_summary_columns(9, 4) == 128 * 4
    assert vocabulary_verification_summary_columns(16, 4) == 128 * 4

    spec = SpeculationParameters(
        method="dspark",
        draft_tokens=7,
        max_draft_tokens=7,
        packed_verification=True,
        draft_prefix_selection="gpu",
        token_capacity=1536,
        graph_budget=64,
    )
    params_base = _make_dp_ep_params(
        max_concurrency=256,
        dp_ep_narrow_max_fleet_concurrency=32,
        speculation=spec,
        speculative_schedule="split",
        split_speculative_drafts=5,
        sa_extension_depth=0,
    )
    params_sa = _make_dp_ep_params(
        max_concurrency=256,
        dp_ep_narrow_max_fleet_concurrency=32,
        speculation=spec,
        speculative_schedule="split",
        split_speculative_drafts=5,
        sa_extension_depth=10,
    )
    cfg_base = PreparationConfig(parameters=params_base, devices=(0, 1, 2, 3))
    cfg_sa = PreparationConfig(parameters=params_sa, devices=(0, 1, 2, 3))

    base_narrow = set(cfg_base.narrow_split_packed_speculative_shapes)
    sa_narrow = set(cfg_sa.narrow_split_packed_speculative_shapes)
    assert base_narrow.issubset(sa_narrow)
    for expected in ((1, 16), (2, 32), (4, 64), (8, 128), (16, 256), (32, 512)):
        assert expected in sa_narrow
    assert cfg_sa.emitted_narrow_packed_speculative_shapes == cfg_sa.narrow_split_packed_speculative_shapes
    assert cfg_sa.narrow_decode_tokens == 512
    assert cfg_sa.narrow_sizing.verification_samples == 32 * 16
    # Graphs >= 24 tokens use local_full_projection Engram (no 5x AR), so Narrow PCIe AR slab
    # tracks narrow_all_reduce_tokens directly (256 base / 512 SA, both far below old 5 * 192 = 960).
    assert cfg_base.narrow_pcie_all_reduce_tokens == cfg_base.narrow_all_reduce_tokens == 256
    assert cfg_sa.narrow_pcie_all_reduce_tokens == cfg_sa.narrow_all_reduce_tokens == 512

    # Exact graph-count delta matches added Narrow SA rungs: 7 top rungs across batches
    # (1, 2, 4, 6, 8, 16, 32), 5 intermediate tile-aligned midpoints for B >= 4,
    # 4 exact full-split-wave endpoints for B = 1, 2, 6, 32, and the 2 missing
    # eight-rows-per-lane packed-demand rungs for B=8 (64) and B=16 (128).
    for expected in (
        (1, 16),
        (2, 32),
        (4, 40),
        (4, 64),
        (6, 48),
        (6, 96),
        (8, 64),
        (8, 80),
        (8, 128),
        (16, 128),
        (16, 176),
        (16, 256),
        (32, 256),
        (32, 512),
    ):
        assert expected in sa_narrow
    narrow_by_batch: dict[int, list[int]] = {}
    for b, p in sorted(sa_narrow):
        narrow_by_batch.setdefault(b, []).append(p)
    assert max(len(rungs) for rungs in narrow_by_batch.values()) <= 12
    base_n_count = _speculative_packed_graph_count(
        cfg_base.narrow_packed_speculative_shapes,
        cfg_base.speculative_schedule,
        split_shapes=cfg_base.narrow_split_packed_speculative_shapes,
    )
    sa_n_count = _speculative_packed_graph_count(
        cfg_sa.narrow_packed_speculative_shapes,
        cfg_sa.speculative_schedule,
        split_shapes=cfg_sa.narrow_split_packed_speculative_shapes,
    )
    assert sa_n_count - base_n_count == len(sa_narrow - base_narrow) == 18

    # memory_report matches both `split` and `both` schedules.
    rep_split = _speculative_memory_report(cfg_sa, wide_packed_graph_count=1, narrow_graphs=sa_n_count)
    assert rep_split["narrow_packed_speculative_shapes"] == cfg_sa.narrow_split_packed_speculative_shapes

    params_both = _make_dp_ep_params(
        max_concurrency=256,
        dp_ep_narrow_max_fleet_concurrency=32,
        speculation=spec,
        speculative_schedule="both",
        split_speculative_drafts=5,
        sa_extension_depth=10,
    )
    cfg_both = PreparationConfig(parameters=params_both, devices=(0, 1, 2, 3))
    rep_both = _speculative_memory_report(cfg_both, wide_packed_graph_count=1, narrow_graphs=1)
    assert rep_both["narrow_split_packed_speculative_shapes"] == cfg_both.narrow_split_packed_speculative_shapes
    assert (32, 512) in rep_both["narrow_split_packed_speculative_shapes"]

    # Collective byte estimate matches widened VP sampling/logprob summaries while staying identical at sa=0.
    coll_base = dp_ep_narrow_collective_bytes(
        4,
        max_fleet_concurrency=32,
        prefill_chunk=4096,
        speculation=True,
        widths=spec.widths,
        draft_tokens=spec.draft_tokens,
        token_capacity=1536,
        graph_budget=64,
        vocabulary_parallel_sampling=True,
        speculative_schedule="split",
        split_speculative_drafts=5,
        sa_extension_depth=0,
    )
    coll_sa = dp_ep_narrow_collective_bytes(
        4,
        max_fleet_concurrency=32,
        prefill_chunk=4096,
        speculation=True,
        widths=spec.widths,
        draft_tokens=spec.draft_tokens,
        token_capacity=1536,
        graph_budget=64,
        vocabulary_parallel_sampling=True,
        speculative_schedule="split",
        split_speculative_drafts=5,
        sa_extension_depth=10,
    )
    # Exact collective byte delta matches widened PCIe AR (256 -> 512), sampling (64*world -> 128*world,
    # 192 -> 512 rows), logprob (512*world, 192 -> 512 rows), and context summaries.
    from hyperflare_recipes.components.speculation import SpeculativeAcceptance
    from hyperflare_recipes.components.vocabulary_sampling import (
        SUMMARY_WORDS,
        _resolve_summary_words,
    )
    from hyperflare_recipes.recipes.deepseek41.config import (
        _IPC_SLAB_ALIGNMENT,
        _align_up,
        _dcp_all_gather_slab_bytes,
    )

    ar_shards = 4 + 2 * (4 - 1)

    def _ar_slab(tok: int) -> int:
        return 2 * _align_up(tok * 5120 * 2 * ar_shards, _IPC_SLAB_ALIGNMENT)

    expected_delta = (
        _ar_slab(cfg_sa.narrow_pcie_all_reduce_tokens)
        - _ar_slab(cfg_base.narrow_pcie_all_reduce_tokens)
        + _dcp_all_gather_slab_bytes(4, 32 * 16, 128 * 4)
        - _dcp_all_gather_slab_bytes(4, 32 * 6, 64 * 4)
        + _dcp_all_gather_slab_bytes(4, 32 * 16, 512 * 4)
        - _dcp_all_gather_slab_bytes(4, 32 * 6, 512 * 4)
    )
    assert coll_sa - coll_base == expected_delta

    # _narrow_collective_runtimes allocates sampling AllGather with columns=128*world when sa=10
    # vs 64*world when sa=0, and every emitted narrow graph width {1, 6, 16} aligns its summary_words
    # exactly to the runtime's per-rank column width (2 * summary_words == columns // world).
    recorded: list[tuple[str, dict]] = []

    def _fake_ag(group, device, **kw):
        recorded.append(("ag", kw))
        cols = kw["columns"]
        return SimpleNamespace(
            world_size=4,
            max_batch_size=kw["max_rows"],
            heads_per_rank=cols // (4 * 64),
            total_heads=cols // 64,
            query_head_dim=64,
            **kw,
        )

    monkeypatch.setattr(
        bootstrap_mod,
        "create_all_reduce_runtime",
        lambda group, device, **kw: recorded.append(("ar", kw)) or SimpleNamespace(**kw),
    )
    monkeypatch.setattr(
        bootstrap_mod,
        "create_dma_all_reduce_runtime",
        lambda group, device, **kw: recorded.append(("dma", kw)) or SimpleNamespace(**kw),
    )
    monkeypatch.setattr(bootstrap_mod, "create_all_gather_runtime", _fake_ag)
    monkeypatch.setattr(
        bootstrap_mod,
        "create_result_broadcast_runtime",
        lambda group, device, **kw: recorded.append(("bcast", kw)) or SimpleNamespace(**kw),
    )

    core_storage = SimpleNamespace(peer_storage=object())
    rt_base = _narrow_collective_runtimes(
        cfg_base, None, torch.device("cpu"), coordinator=None, core_storage=core_storage,
        verification_samples=cfg_base.narrow_sizing.verification_samples,
    )
    assert rt_base.sampling.columns == 64 * 4
    assert rt_base.sampling.max_rows == 32 * 6
    assert rt_base.context is None
    assert 2 * _resolve_summary_words(SUMMARY_WORDS, rt_base.sampling) == rt_base.sampling.columns // 4

    recorded.clear()
    rt_sa = _narrow_collective_runtimes(
        cfg_sa, None, torch.device("cpu"), coordinator=None, core_storage=core_storage,
        verification_samples=cfg_sa.narrow_sizing.verification_samples,
    )
    assert rt_sa.sampling.columns == 128 * 4
    assert rt_sa.sampling.max_rows == 32 * 16
    assert rt_sa.logprob.max_rows == 32 * 16
    assert rt_sa.context is None
    # Verify PreparedVocabularySoftmax and PreparedVocabularyBlockVerification summary widths across
    # all narrow widths (1, 6, 8, 16) match rt_sa.sampling's per-rank column geometry exactly.
    per_rank_cols = rt_sa.sampling.heads_per_rank * rt_sa.sampling.query_head_dim
    assert per_rank_cols == 128
    assert 2 * _resolve_summary_words(SUMMARY_WORDS, rt_sa.sampling) == per_rank_cols
    for w in (1, 6, 8, 16):
        req_words = max(SUMMARY_WORDS, 4 * (1 << (w - 1).bit_length()))
        assert 2 * _resolve_summary_words(req_words, rt_sa.sampling) == per_rank_cols
    bcast_kw = next(kw for kind, kw in recorded if kind == "bcast")
    assert bcast_kw["layouts"][0] == SpeculativeAcceptance.broadcast_layout(32, 16)

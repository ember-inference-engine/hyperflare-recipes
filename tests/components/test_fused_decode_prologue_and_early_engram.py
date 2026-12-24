# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for fused decode prologue defaults and early L1 Engram publication."""

import inspect
import pickle
from types import SimpleNamespace

import torch

from hyperflare_recipes.components import packed_speculation, paged_batch, parallel_draft
from hyperflare_recipes.recipes.deepseek41.bootstrap import _SPECULATION_POLICY
from hyperflare_recipes.recipes.deepseek41 import decoder as ds_decoder


def test_fused_prologue_defaults_stay_opt_in_on_shared_components():
    assert inspect.signature(paged_batch.pack_engram_metadata).parameters["fuse_decode_prologue"].default is False
    assert inspect.signature(paged_batch.Metadata.pack).parameters["fuse_decode_prologue"].default is False
    assert inspect.signature(paged_batch.Metadata.pack).parameters["page_row_indices"].default is None
    assert inspect.signature(paged_batch.PreparedBatch.__init__).parameters["fuse_decode_prologue"].default is False
    assert paged_batch.PreparedBatch.fuse_decode_prologue is False
    assert parallel_draft.PreparedParallelDraftRound.fuse_decode_prologue is False
    assert parallel_draft.PreparedParallelDraftRound.supports_early_engram_publish is False
    assert packed_speculation.PreparedPackedSpeculativeRound.fuse_decode_prologue is False
    assert packed_speculation.PreparedPackedSpeculativeRound.early_engram_publish is False


def test_deepseek41_speculation_policy_enables_fused_prologue_and_is_picklable():
    restored = pickle.loads(pickle.dumps(_SPECULATION_POLICY))
    assert restored.decode.fuse_decode_prologue is True


def test_metadata_pack_page_row_indices_matches_preindexed_pages():
    starts = torch.tensor([10, 20, 30], dtype=torch.int64)
    lengths = torch.tensor([2, 0, 3], dtype=torch.int32)
    state_rows = torch.tensor([4, 5, 6], dtype=torch.int64)
    all_pages = torch.arange(24, dtype=torch.int32).reshape(6, 4)
    page_row_indices = torch.tensor([5, 1, 3], dtype=torch.int64)
    tokens = torch.tensor(
        [[100, 101, 102], [200, 201, 202], [300, 301, 302]],
        dtype=torch.int64,
    )
    live_rows = torch.tensor([3], dtype=torch.int32)

    direct = paged_batch.Metadata.pack(
        starts,
        lengths,
        state_rows,
        all_pages[page_row_indices],
        tokens,
        live_rows,
        token_capacity=8,
        sample_count=9,
        max_query_tokens=3,
    )
    indexed = paged_batch.Metadata.pack(
        starts,
        lengths,
        state_rows,
        all_pages,
        tokens,
        live_rows,
        token_capacity=8,
        sample_count=9,
        max_query_tokens=3,
        page_row_indices=page_row_indices,
    )

    assert torch.equal(direct.token_ids, indexed.token_ids)
    assert torch.equal(direct.sample_indices, indexed.sample_indices)
    assert torch.equal(direct.query_start_loc, indexed.query_start_loc)
    assert torch.equal(direct.state_rows, indexed.state_rows)
    assert torch.equal(direct.starts, indexed.starts)
    assert torch.equal(direct.lengths, indexed.lengths)
    assert torch.equal(direct.requests, indexed.requests)
    assert torch.equal(direct.positions, indexed.positions)
    assert torch.equal(direct.page_table, indexed.page_table)
    assert torch.equal(direct.token_page_table, indexed.token_page_table)
    assert torch.equal(direct.live_counts, indexed.live_counts)


def test_pack_engram_metadata_cpu_reference():
    row_slot_ids = torch.tensor([2, 0, 99], dtype=torch.int32)
    proposal_active = torch.tensor([True, True, False], dtype=torch.bool)
    admitted = torch.tensor([True, False, True], dtype=torch.bool)
    query_lengths = torch.tensor([3, 2, 1], dtype=torch.int32)
    request_state_rows = torch.tensor([[10], [20], [30], [40]], dtype=torch.int64)
    starts = torch.tensor([7, 8, 9], dtype=torch.int64)
    candidates = torch.tensor(
        [[11, 12, 13, 14], [21, 22, 23, 24], [31, 32, 33, 34]],
        dtype=torch.int64,
    )
    live_rows = torch.tensor([2], dtype=torch.int32)

    meta = paged_batch.pack_engram_metadata(
        row_slot_ids,
        proposal_active,
        admitted,
        query_lengths,
        request_state_rows,
        starts,
        candidates,
        live_rows,
        token_capacity=6,
        capacity=4,
    )

    assert isinstance(meta, paged_batch.EngramMetadata)
    assert torch.equal(meta.token_ids, torch.tensor([11, 12, 13, 0, 0, 0], dtype=torch.int64))
    assert torch.equal(meta.query_start_loc, torch.tensor([0, 3, 3, 3], dtype=torch.int32))
    assert torch.equal(meta.state_rows, torch.tensor([30, 0, 0], dtype=torch.int64))
    assert torch.equal(meta.starts, torch.tensor([7, 8, 9], dtype=torch.int64))
    assert torch.equal(meta.lengths, torch.tensor([3, 0, 0], dtype=torch.int32))
    assert torch.equal(meta.live_counts, torch.tensor([3, 2], dtype=torch.int32))


def test_early_engram_publish_dispatches_first_layer_when_deferred():
    assert parallel_draft._decoder_accepts_prepublished_raw_history(
        object.__new__(ds_decoder.PreparedDecoder)
    ) is True

    calls = []
    sentinel = torch.tensor([42], dtype=torch.int64)

    class _TableRequests:
        def publish_first_layer(self, meta):
            calls.append(("first_layer", meta))
            return sentinel

        def __call__(self, meta):
            calls.append(("full", meta))
            return sentinel

    owner = SimpleNamespace(
        inputs=SimpleNamespace(
            request_state_rows=torch.tensor([[10], [20]], dtype=torch.int64),
            live_rows=torch.tensor([1], dtype=torch.int32),
        ),
        requests=SimpleNamespace(capacity=2),
    )
    decoder = SimpleNamespace(
        defer_l15_engram_publish=True,
        table_requests=_TableRequests(),
    )
    round_op = object.__new__(packed_speculation.PreparedPackedSpeculativeRound)
    round_op.early_engram_publish = True
    round_op.fuse_decode_prologue = False
    round_op.source = SimpleNamespace(owner=owner)
    round_op.target = SimpleNamespace(
        supports_early_engram_publish=True,
        decoder=decoder,
        target_token_capacity=4,
    )

    proposal = SimpleNamespace(
        active=torch.tensor([True, False]),
        before=torch.tensor([5, 0], dtype=torch.int64),
        candidates=torch.tensor([[101, 102], [0, 0]], dtype=torch.int64),
    )
    admitted = torch.tensor([True, False])
    row_slots = torch.tensor([1, 0], dtype=torch.int32)
    q_lengths = torch.tensor([2, 0], dtype=torch.int32)

    out = round_op._maybe_publish_early_engram(proposal, admitted, row_slots, q_lengths)
    assert out is sentinel
    assert len(calls) == 1
    assert calls[0][0] == "first_layer"
    assert torch.equal(calls[0][1].token_ids, torch.tensor([101, 102, 0, 0], dtype=torch.int64))
    assert torch.equal(calls[0][1].state_rows, torch.tensor([20, 0], dtype=torch.int64))

    # When early_engram_publish is False, nothing is published.
    round_op.early_engram_publish = False
    assert round_op._maybe_publish_early_engram(proposal, admitted, row_slots, q_lengths) is None
    assert len(calls) == 1

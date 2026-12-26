# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for shared declaration examples and split-pool allocation."""

import gc
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import dspark, paged_resume, parallel_draft
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41 import bootstrap
from hyperflare_recipes.recipes.deepseek41.decoder import Scratch


class _FakeFunctional:
    def functional(self, *args, **kwargs):
        return self


def test_published_owner_cannot_keep_a_view_of_released_declaration_storage():
    from hyperflare_recipes.recipes.deepseek41.plan_owner_audit import (
        check_plan_owners, declaration_storages,
    )

    slab = torch.empty(128, dtype=torch.uint8)
    examples = {"scratch.attention_logits_overlay.float32": slab}
    tracked = declaration_storages(examples)
    view = slab[32:].view(torch.bfloat16)
    examples.clear()
    del slab
    unrelated = torch.empty_like(view)
    check_plan_owners(tracked, [(1, (unrelated,))])
    with pytest.raises(RuntimeError, match=r"plan 2 .*attention_logits_overlay"):
        check_plan_owners(tracked, [(2, ({"output": view},))])
    del view
    assert all(ref.expired() for ref, _ in tracked.values())


def test_published_owner_namespace_cannot_hide_a_declaration_view():
    from hyperflare_recipes.recipes.deepseek41.plan_owner_audit import (
        check_plan_owners, declaration_storages,
    )

    slab = torch.empty(128, dtype=torch.uint8)
    examples = {"scratch.attention_logits_overlay.float32": slab}
    tracked = declaration_storages(examples)
    view = slab[32:].view(torch.bfloat16)
    examples.clear()
    del slab
    cyclic = SimpleNamespace(binding=SimpleNamespace(views={"output": view}))
    cyclic.binding.self = cyclic
    with pytest.raises(RuntimeError, match=r"plan 3 .*binding.*attention_logits_overlay"):
        check_plan_owners(tracked, [(3, (cyclic,))])
    cyclic.binding.self = None
    del cyclic, view
    gc.collect()
    check_plan_owners(tracked, [(4, (SimpleNamespace(),))])
    assert all(ref.expired() for ref, _ in tracked.values())

    root_slab = torch.empty(64, dtype=torch.uint8)
    root_tracked = declaration_storages(SimpleNamespace(scratch={"slab": root_slab}))
    root_view = root_slab[16:].view(torch.bfloat16)
    del root_slab
    check_plan_owners(root_tracked, [(5, (SimpleNamespace(binding={"other": object()}),))])
    with pytest.raises(RuntimeError, match=r"plan 6 .*binding.*slab"):
        check_plan_owners(root_tracked, [(6, (SimpleNamespace(binding={"output": root_view}),))])
    del root_view
    assert all(ref.expired() for ref, _ in root_tracked.values())


@pytest.mark.parametrize("retainer", ["closure", "partial", "slot"])
def test_declaration_release_detects_view_of_displaced_slab(retainer):
    from functools import partial
    from hyperflare_recipes.recipes.deepseek41.plan_owner_audit import (
        check_declaration_release, declaration_storages,
    )

    class Slot:
        __slots__ = ("view",)

    def retain(view):
        if retainer == "closure":
            return lambda: view
        if retainer == "partial":
            return partial(torch.numel, view)
        holder = Slot()
        holder.view = view
        return holder

    first = torch.empty(128, dtype=torch.uint8)
    escaped = retain(first[16:].view(torch.bfloat16))
    examples = {"scratch.attention_logits_overlay.float32": torch.empty(256, dtype=torch.uint8)}
    tracked = declaration_storages(examples, {"first": first})
    examples.clear()
    del first
    with pytest.raises(RuntimeError, match="first.*after preparation freeze"):
        check_declaration_release(tracked)
    del escaped
    check_declaration_release(tracked)


def test_scratch_allocate_logits_row_overrides_and_validation():
    examples = {}
    first = Scratch.allocate(
        8,
        16,
        1,
        "cpu",
        local_logits_rows=4,
        full_logits_rows=0,
        examples=examples,
        include_engram=False,
    )
    assert first.local_logits.shape == (4, 129280)
    assert first.logits.data_ptr() == first.local_logits.data_ptr()
    assert first.logits.shape == first.local_logits.shape

    explicit_full = Scratch.allocate(
        8,
        16,
        4,
        "cpu",
        local_logits_rows=2,
        full_logits_rows=3,
        examples=examples,
        include_engram=False,
    )
    assert explicit_full.local_logits.shape == (2, 129280 // 4)
    assert explicit_full.logits.shape == (3, 129280)

    for kwargs in (
        {"local_logits_rows": -1},
        {"full_logits_rows": -1},
        {"local_logits_rows": True},
        {"full_logits_rows": False},
    ):
        with pytest.raises(ValueError, match="nonnegative integer"):
            Scratch.allocate(4, 4, 1, "cpu", include_engram=False, **kwargs)


def test_metadata_allocate_shares_page_tables_when_examples_given():
    examples = {}
    large = Metadata.allocate(16, 4, 8, "cpu", examples=examples)
    small = Metadata.allocate(8, 2, 8, "cpu", examples=examples)

    assert large.page_table.shape == (4, 8)
    assert small.page_table.shape == (2, 8)
    assert small.page_table.data_ptr() == large.page_table.data_ptr()
    assert torch.all(small.page_table == -1)

    assert large.token_page_table.shape == (16, 8)
    assert small.token_page_table.shape == (8, 8)
    assert small.token_page_table.data_ptr() == large.token_page_table.data_ptr()
    assert torch.all(small.token_page_table == -1)

    single_row = Metadata.allocate(8, 1, 8, "cpu", examples=examples)
    assert single_row.page_table.data_ptr() == large.page_table.data_ptr()
    assert single_row.token_page_table.shape == (8, 8)
    assert single_row.token_page_table.data_ptr() == single_row.page_table.data_ptr()


def test_speculative_preparation_max_batch_dp_ep_and_release():
    recorded = []

    class _FakeScratch:
        @staticmethod
        def allocate(tokens, samples, world, device, *, experts, top_k, full_logits_rows=None, candidate_tokens=None):
            recorded.append((tokens, samples, world, experts, top_k, full_logits_rows, candidate_tokens))
            return SimpleNamespace(tokens=tokens)

    weights = SimpleNamespace(
        shard=SimpleNamespace(rank=0, world_size=4),
        config=SimpleNamespace(draft=SimpleNamespace(experts=64, top_k=4)),
    )
    pool = SimpleNamespace(backing=torch.zeros(1, device="cpu"))
    requests = SimpleNamespace(capacity=128, generation=torch.zeros(128, dtype=torch.int64))
    forwards = SimpleNamespace(scratch=_FakeScratch)
    meta_examples = {"keep": torch.zeros(1)}

    prep = dspark.SpeculativePreparation(
        weights,
        tables=None,
        pool=pool,
        requests=requests,
        inputs=None,
        scratch=SimpleNamespace(),
        draft_tokens=7,
        completion=None,
        frame=None,
        sequence=None,
        session=None,
        workspace=None,
        runtime=None,
        vocabulary_runtime=None,
        markov_runtime=None,
        coordinator=None,
        forwards=forwards,
        metadata_examples=meta_examples,
        max_batch=8,
        draft_scratch_kwargs={"full_logits_rows": 0, "candidate_tokens": 1},
    )
    assert recorded == [(56, 56, 1, 64, 4, 0, 1)]
    dspark.SpeculativePreparation(
        weights,
        tables=None,
        pool=pool,
        requests=requests,
        inputs=None,
        scratch=SimpleNamespace(),
        draft_tokens=7,
        completion=None,
        frame=None,
        sequence=None,
        session=None,
        workspace=None,
        runtime=object(),
        vocabulary_runtime=None,
        markov_runtime=None,
        coordinator=None,
        forwards=forwards,
        max_batch=8,
        draft_scratch_kwargs={"candidate_tokens": 1},
    )
    assert recorded[-1] == (56, 56, 4, 64, 4, None, 1)
    # Default draft_scratch_kwargs=None passes no extra kwargs (matches deepseek4).
    dspark.SpeculativePreparation(
        weights,
        tables=None,
        pool=pool,
        requests=requests,
        inputs=None,
        scratch=SimpleNamespace(),
        draft_tokens=7,
        completion=None,
        frame=None,
        sequence=None,
        session=None,
        workspace=None,
        runtime=object(),
        vocabulary_runtime=None,
        markov_runtime=None,
        coordinator=None,
        forwards=forwards,
        max_batch=8,
    )
    assert recorded[-1] == (56, 56, 4, 64, 4, None, None)
    assert prep.metadata_examples is meta_examples
    prep.release_examples()
    assert prep.scratch is None
    assert prep.draft_scratch is None
    assert prep.metadata_examples is None

    for bad in (0, -4, True, 2.5):
        with pytest.raises(ValueError, match="positive integer"):
            dspark.SpeculativePreparation(
                weights,
                tables=None,
                pool=pool,
                requests=requests,
                inputs=None,
                scratch=SimpleNamespace(),
                draft_tokens=7,
                completion=None,
                frame=None,
                sequence=None,
                session=None,
                workspace=None,
                runtime=None,
                vocabulary_runtime=None,
                markov_runtime=None,
                coordinator=None,
                forwards=forwards,
                max_batch=bad,
            )


def test_prepared_markov_and_resume_reuse_shared_examples(monkeypatch):
    markov_ptrs = []

    def _fake_embedding(weight, tokens, out, **kwargs):
        markov_ptrs.append(("embed", out.data_ptr(), tuple(out.shape)))
        return _FakeFunctional()

    def _fake_proj(embedding, head, projected, **kwargs):
        markov_ptrs.append(("proj", projected.data_ptr(), tuple(projected.shape)))
        return _FakeFunctional()

    monkeypatch.setattr(dspark, "PreparedEmbedding", _fake_embedding)
    monkeypatch.setattr(dspark, "QuantizedProjection", _fake_proj)
    monkeypatch.setattr(dspark, "UnquantizedProjection", _fake_proj)

    examples = {}
    weights = SimpleNamespace(
        shard=SimpleNamespace(rank=0, world_size=1),
        config=SimpleNamespace(draft=SimpleNamespace(markov_rank=16)),
        draft=SimpleNamespace(
            markov_embedding=torch.empty((1, 16), dtype=torch.bfloat16),
            markov_head=SimpleNamespace(out_features=129280),
        ),
        head=SimpleNamespace(out_features=129280),
    )
    dspark.PreparedMarkov(
        weights,
        torch.zeros(4, dtype=torch.int32),
        runtime=None,
        coordinator=None,
        session=None,
        name="m4",
        examples=examples,
    )
    dspark.PreparedMarkov(
        weights,
        torch.zeros(2, dtype=torch.int32),
        runtime=None,
        coordinator=None,
        session=None,
        name="m2",
        examples=examples,
    )
    assert markov_ptrs[0][1] == markov_ptrs[2][1]
    assert markov_ptrs[1][1] == markov_ptrs[3][1]
    assert "dspark.markov.projected" in {key[0] for key in examples}
    local_backing_ptr = examples[("scratch.local_logits", torch.float32, torch.device("cpu"))].data_ptr()

    resume_ptrs = []

    class _FakeResumeState(_FakeFunctional):
        def __init__(self, *args, **kwargs):
            self.hidden = torch.empty((2, 16), dtype=torch.bfloat16)
            self.validation_input = torch.empty(1)
            self.validation_sum = torch.empty(1)

    class _FakeSampling(_FakeFunctional):
        def __init__(self, logits, *args, **kwargs):
            pass

        def prepare(self):
            pass

    monkeypatch.setattr(paged_resume, "PreparedResumeState", _FakeResumeState)
    monkeypatch.setattr(paged_resume, "PreparedAllReduce", lambda *a, **kw: _FakeFunctional())
    monkeypatch.setattr(
        paged_resume,
        "PreparedVocabularyProjection",
        lambda hidden, head, local, logits, **kw: (resume_ptrs.append((local.data_ptr(), logits.data_ptr())), _FakeFunctional())[1],
    )
    monkeypatch.setattr(paged_resume, "PreparedSampling", _FakeSampling)

    pool = SimpleNamespace(backing=torch.zeros(1, device="cpu"), last_hidden=torch.empty((4, 16), dtype=torch.bfloat16))
    inputs = SimpleNamespace(
        row_slot_ids=torch.zeros(4, dtype=torch.int32),
        row_generations=torch.zeros(4, dtype=torch.int32),
        live_rows=torch.ones(1, dtype=torch.int32),
        request_state_rows=torch.zeros(4, dtype=torch.int32),
    )
    requests = SimpleNamespace(vocab_size=129280)
    paged_resume.PreparedResume(
        weights,
        requests,
        pool,
        inputs,
        None,
        None,
        None,
        rows=2,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name="r2",
        logits_dtype=torch.float32,
        gather=False,
        examples=examples,
    )
    assert resume_ptrs == [(local_backing_ptr, local_backing_ptr)]


def test_prepare_speculation_catalogs_allocates_split_storage_inside_split_pool(monkeypatch):
    from hyperflare_recipes.components import packed_speculation

    events = []

    class _FakePool:
        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, exc_type, exc, tb):
            events.append("exit")
            return False

    class _FakeRound:
        def __init__(self, owner, batch, width, name, **kwargs):
            self.probability_shape = (batch, width, 64)
            self.vocabulary_parallel = False
            self.validator = None

        def prepare(self):
            pass

    def _fake_allocate(*args, **kwargs):
        events.append("allocate")
        return SimpleNamespace(host_resources=())

    monkeypatch.setattr(parallel_draft, "PreparedParallelDraftRound", _FakeRound)
    monkeypatch.setattr(packed_speculation.SplitProposalStorage, "allocate", staticmethod(_fake_allocate))
    monkeypatch.setattr(packed_speculation, "PreparedSplitProposalRound", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(packed_speculation, "PreparedSplitVerifyRound", lambda *a, **kw: SimpleNamespace())

    config = SimpleNamespace(
        request_capacity=4,
        speculative_schedule="split",
        packed_grammar_mask=False,
        draft_tokens=1,
        resolved_split_drafts=1,
        is_dfly2=False,
        speculative_widths=(2,),
        speculative_shapes=(),
        packed_speculative_shapes=((4, 8),),
        narrow_speculative_shapes=(),
        narrow_packed_speculative_shapes=((2, 4),),
    )
    spec = SimpleNamespace(requests=SimpleNamespace(vocab_size=64))
    bootstrap._prepare_speculation_catalogs(
        config,
        spec,
        spec,
        add=lambda *a, **kw: None,
        buffers={},
        requests=spec.requests,
        forward_inputs=("query_lengths",),
        host_allocate=lambda _name, shape, dtype: SimpleNamespace(
            host_view=torch.zeros(shape, dtype=dtype),
            device_view=torch.zeros(shape, dtype=dtype),
        ),
        device=torch.device("cpu"),
        split_pool=_FakePool(),
    )
    assert events == ["enter", "allocate", "exit", "enter", "allocate", "exit"]


def test_prefill_candidate_tokens_excludes_suffix_packed_4k_shapes():
    from hyperflare_recipes.components.packed_prefill import (
        DEFAULT_PACKED_PREFILL_CANDIDATES,
        FULL_4K_WIDE_PACKED_PREFILL_CANDIDATES,
        WIDE_PACKED_PREFILL_CANDIDATES,
    )

    all_full_4k = (
        DEFAULT_PACKED_PREFILL_CANDIDATES
        + WIDE_PACKED_PREFILL_CANDIDATES
        + FULL_4K_WIDE_PACKED_PREFILL_CANDIDATES
    )
    # Every full-4K shape has req_tokens > 128 and routes layers >= 20 through PreparedDecoderSuffix,
    # so prefill_storage.attention.candidates stays bounded at 2048 (from (16, 128, 2048)) instead of 4096.
    assert (
        bootstrap._prefill_candidate_tokens(
            4096,
            all_full_4k,
            decoder_start=20,
            candidate_source_layer_id=20,
        )
        == 2048
    )
    assert (
        bootstrap._prefill_candidate_tokens(
            4096,
            DEFAULT_PACKED_PREFILL_CANDIDATES,
            decoder_start=20,
            candidate_source_layer_id=20,
        )
        == 2048
    )
    assert (
        bootstrap._prefill_candidate_tokens(
            4096,
            (),
            decoder_start=20,
            candidate_source_layer_id=20,
        )
        == 128
    )
    assert (
        bootstrap._prefill_candidate_tokens(
            64,
            (),
            decoder_start=20,
            candidate_source_layer_id=20,
        )
        == 64
    )
    # Without a decoder boundary or when candidate selection precedes decoder_start, keep full chunk size.
    assert (
        bootstrap._prefill_candidate_tokens(
            4096,
            all_full_4k,
            decoder_start=None,
            candidate_source_layer_id=20,
        )
        == 4096
    )
    assert (
        bootstrap._prefill_candidate_tokens(
            4096,
            all_full_4k,
            decoder_start=20,
            candidate_source_layer_id=14,
        )
        == 4096
    )


def test_prepared_decoder_suffix_shares_metadata_examples_and_isolates_default():
    from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix
    from ignition.preparation.examples import declaration_tensor

    meta_examples = {}
    declaration_tensor(meta_examples, "metadata.page_table", (16, 32), torch.int32, "cpu").fill_(-1)
    declaration_tensor(meta_examples, "metadata.token_page_table", (4096, 32), torch.int32, "cpu").fill_(-1)
    pages_ptr = meta_examples[("metadata.page_table", torch.int32, torch.device("cpu"))].data_ptr()
    tok_pages_ptr = meta_examples[("metadata.token_page_table", torch.int32, torch.device("cpu"))].data_ptr()

    # Multi-request suffix shares both page_table and token_page_table with metadata_examples.
    src_multi = Metadata.allocate(4096, 16, 32, "cpu", max_query_tokens=256, examples=meta_examples)
    suffix_multi = PreparedDecoderSuffix(src_multi, examples=meta_examples)
    assert suffix_multi.capacity == 2048
    assert suffix_multi.metadata.page_table.shape == (16, 32)
    assert suffix_multi.metadata.token_page_table.shape == (2048, 32)
    assert suffix_multi.metadata.page_table.data_ptr() == pages_ptr
    assert suffix_multi.metadata.token_page_table.data_ptr() == tok_pages_ptr
    assert torch.all(suffix_multi.metadata.page_table == -1)
    assert torch.all(suffix_multi.metadata.token_page_table == -1)

    # Single-request suffix expands page_table without allocating a new token_page_table.
    src_solo = Metadata.allocate(4096, 1, 32, "cpu", max_query_tokens=4096, examples=meta_examples)
    suffix_solo = PreparedDecoderSuffix(src_solo, examples=meta_examples)
    assert suffix_solo.capacity == 128
    assert suffix_solo.metadata.page_table.data_ptr() == pages_ptr
    assert suffix_solo.metadata.token_page_table.data_ptr() == pages_ptr
    assert suffix_solo.metadata.token_page_table.stride() == (0, 1)

    # Default examples=None keeps isolated storage.
    suffix_private = PreparedDecoderSuffix(src_multi)
    assert suffix_private.metadata.page_table.data_ptr() != pages_ptr
    assert suffix_private.metadata.token_page_table.data_ptr() != tok_pages_ptr


def test_prepared_mxfp4_indexer_shares_examples_and_isolates_default(monkeypatch):
    from hyperflare_recipes.components import mxfp4_indexer

    monkeypatch.setattr(mxfp4_indexer.dsa, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(mxfp4_indexer.dsa, "invocation_from_tensors", lambda caps, **kw: kw)
    monkeypatch.setattr(
        mxfp4_indexer.dsa,
        "plan",
        lambda caps, invocation=None: SimpleNamespace(request=lambda **kw: kw, handle=1),
    )
    monkeypatch.setattr(mxfp4_indexer, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(mxfp4_indexer, "register_finalizer", lambda *a, **kw: None)

    examples = {}
    bootstrap._preseed_decoder_suffix_examples(
        examples,
        prefill_capacities=(128, 512, 2048),
        packed_prefill_shapes=(),
        decoder_start=None,
        output_world=1,
        world_size=4,
        device="cpu",
        index_n_heads=32,
        max_indexer_rows=2048,
    )
    packed_backing = examples[("mxfp4_indexer.packed", torch.uint8, torch.device("cpu"))].data_ptr()
    scales_backing = examples[("mxfp4_indexer.scales", torch.uint8, torch.device("cpu"))].data_ptr()
    assert packed_backing != scales_backing

    cache = torch.zeros((4, 64 * 68), dtype=torch.uint8)
    for rows in (128, 512, 2048):
        sel = mxfp4_indexer.PreparedMXFP4Indexer(
            torch.zeros((rows, 32, 128), dtype=torch.bfloat16),
            torch.ones((rows, 32), dtype=torch.float32),
            cache,
            torch.zeros((rows, 4), dtype=torch.int32),
            torch.full((rows,), 64, dtype=torch.int32),
            torch.tensor([64], dtype=torch.int32),
            torch.empty((rows, 512), dtype=torch.int32),
            page_size=64,
            session=None,
            name=f"idx.{rows}",
            workspace=None,
            examples=examples,
            mode="prefill",
        )
        assert sel.packed.shape == (rows, 32, 64) and sel.packed.is_contiguous()
        assert sel.scales.shape == (rows, 32, 4) and sel.scales.is_contiguous()
        assert sel.packed.data_ptr() == packed_backing
        assert sel.scales.data_ptr() == scales_backing
        assert torch.all(sel.packed == 0)
        assert torch.all(sel.scales == 127)

    # Default examples=None keeps private storage.
    sel_private = mxfp4_indexer.PreparedMXFP4Indexer(
        torch.zeros((128, 32, 128), dtype=torch.bfloat16),
        torch.ones((128, 32), dtype=torch.float32),
        cache,
        torch.zeros((128, 4), dtype=torch.int32),
        torch.full((128,), 64, dtype=torch.int32),
        torch.tensor([64], dtype=torch.int32),
        torch.empty((128, 512), dtype=torch.int32),
        page_size=64,
        session=None,
        name="idx.private",
        workspace=None,
        mode="prefill",
    )
    assert sel_private.packed.data_ptr() != packed_backing
    assert sel_private.scales.data_ptr() != scales_backing


@pytest.mark.parametrize("sharded", [False, True])
def test_prepared_context_shares_preseeded_examples_and_isolates_default(monkeypatch, sharded):
    seen: list[dict[str, int]] = []

    def _fake_proj(source, weight, out, *, name, **kwargs):
        seen[-1][name.rsplit(".", 1)[-1]] = out.data_ptr()
        return _FakeFunctional()

    def _fake_norm(source, weight, out, *, name, **kwargs):
        seen[-1][name.rsplit(".", 1)[-1]] = out.data_ptr()
        return _FakeFunctional()

    def _fake_writer(values, window, slots, *, name, **kwargs):
        seen[-1]["normalized"] = values.data_ptr()
        seen[-1]["slots"] = slots.data_ptr()
        return _FakeFunctional()

    def _fake_gather(local_projected, projected, **kwargs):
        seen[-1]["gather_in"] = local_projected.data_ptr()
        seen[-1]["gather_out"] = projected.data_ptr()
        return _FakeFunctional()

    monkeypatch.setattr(dspark, "QuantizedProjection", _fake_proj)
    monkeypatch.setattr(dspark, "PreparedRMSNorm", _fake_norm)
    monkeypatch.setattr(dspark, "PreparedCompressedCacheWriter", _fake_writer)
    monkeypatch.setattr(dspark, "_prepare_context_gather", _fake_gather)
    monkeypatch.setattr(dspark, "Rotary", lambda cfg, dev: SimpleNamespace(frequencies=torch.zeros(32)))

    hidden = 64
    world = 4 if sharded else 1
    local_hidden = hidden // world
    draft_cfg = SimpleNamespace(layers=3, target_layers=(37, 38, 39))
    examples = {}
    max_suffix, max_aux = bootstrap._preseed_decoder_suffix_examples(
        examples,
        prefill_capacities=(128, 256),
        packed_prefill_shapes=((8, 256, 2048),),
        decoder_start=20,
        output_world=world,
        world_size=4,
        device="cpu",
        draft_config=draft_cfg,
        hidden_size=hidden,
    )
    assert (max_suffix, max_aux) == (1024, 1024)

    expected_ptrs = {
        role: examples[(f"dspark.context.{role}", dtype, torch.device("cpu"))].data_ptr()
        for role, dtype in (
            ("projected", torch.bfloat16),
            ("main", torch.bfloat16),
            ("kv", torch.bfloat16),
            ("normalized", torch.bfloat16),
            ("slots", torch.int64),
        )
    }
    # hidden=64 is smaller than the 512-column normalized row, so kv and
    # normalized keep dedicated fallback roles and remain distinct.
    assert len(set(expected_ptrs.values())) == len(expected_ptrs)
    if sharded:
        # local_projected fits inside the main slab and is intentionally aliased.
        assert ("dspark.context.local_projected", torch.bfloat16, torch.device("cpu")) not in examples

    weights = SimpleNamespace(
        shard=SimpleNamespace(rank=0, world_size=world),
        config=SimpleNamespace(text={"hidden_size": hidden, "rms_norm_eps": 1e-6}),
        draft=SimpleNamespace(
            main_projection=SimpleNamespace(out_features=local_hidden),
            main_norm=torch.ones(hidden, dtype=torch.bfloat16),
            context_kv=SimpleNamespace(out_features=512 * 3),
            layers=tuple(SimpleNamespace(attention={"kv_norm": torch.ones(512, dtype=torch.bfloat16)}) for _ in range(3)),
        ),
    )
    pool = SimpleNamespace(window=lambda idx, draft=True: torch.zeros((4, 128 * 528), dtype=torch.uint8))

    for rows in (128, 256, 512, 1024):
        seen.append({})
        meta = Metadata.allocate(rows, 1, 4, "cpu")
        dspark.PreparedContext(
            weights,
            torch.zeros((rows, 3 * hidden), dtype=torch.bfloat16),
            meta,
            pool,
            session=None,
            name=f"ctx.{rows}",
            workspace=None,
            runtime=object() if sharded else None,
            examples=examples,
        )
        rec = seen[-1]
        if sharded:
            assert rec["main"] == expected_ptrs["main"]
            assert rec["gather_in"] == expected_ptrs["main"]
            assert rec["gather_out"] == expected_ptrs["projected"]
        else:
            assert rec["main"] == expected_ptrs["projected"]
        assert rec["main_norm"] == expected_ptrs["main"]
        assert rec["kv"] == expected_ptrs["kv"]
        assert rec["normalized"] == expected_ptrs["normalized"]
        assert rec["slots"] == expected_ptrs["slots"]

    # Default examples=None allocates isolated storage.
    seen.append({})
    meta = Metadata.allocate(128, 1, 4, "cpu")
    dspark.PreparedContext(
        weights,
        torch.zeros((128, 3 * hidden), dtype=torch.bfloat16),
        meta,
        pool,
        session=None,
        name="ctx.private",
        workspace=None,
        runtime=object() if sharded else None,
    )
    rec = seen[-1]
    assert rec["main_norm"] != expected_ptrs["main"]
    assert rec["kv"] != expected_ptrs["kv"]
    assert rec["normalized"] != expected_ptrs["normalized"]
    assert rec["slots"] != expected_ptrs["slots"]


def test_prepared_context_reuses_routed_scratch_when_declared_and_large_enough(monkeypatch):
    seen: list[dict[str, int]] = []

    def _fake_proj(source, weight, out, *, name, **kwargs):
        seen[-1][name.rsplit(".", 1)[-1]] = out.data_ptr()
        return _FakeFunctional()

    def _fake_norm(source, weight, out, *, name, **kwargs):
        seen[-1][name.rsplit(".", 1)[-1]] = out.data_ptr()
        return _FakeFunctional()

    def _fake_writer(values, window, slots, *, name, **kwargs):
        seen[-1]["normalized"] = values.data_ptr()
        return _FakeFunctional()

    monkeypatch.setattr(dspark, "QuantizedProjection", _fake_proj)
    monkeypatch.setattr(dspark, "PreparedRMSNorm", _fake_norm)
    monkeypatch.setattr(dspark, "PreparedCompressedCacheWriter", _fake_writer)
    monkeypatch.setattr(dspark, "Rotary", lambda cfg, dev: SimpleNamespace(frequencies=torch.zeros(32)))

    hidden = 64
    draft_cfg = SimpleNamespace(layers=3, target_layers=(37, 38, 39))
    examples = {}
    bootstrap._preseed_decoder_suffix_examples(
        examples,
        prefill_capacities=(128, 4096),
        packed_prefill_shapes=(),
        decoder_start=20,
        output_world=1,
        world_size=4,
        device="cpu",
        draft_config=draft_cfg,
        hidden_size=hidden,
        max_ep_routed_tokens=8192,
    )
    device = torch.device("cpu")
    routed_key = ("dp_ep.routed", torch.bfloat16, device)
    assert routed_key in examples
    assert ("dspark.context.projected", torch.bfloat16, device) not in examples
    assert ("dspark.context.main", torch.bfloat16, device) not in examples
    assert ("dspark.context.kv", torch.bfloat16, device) not in examples
    assert ("dspark.context.normalized", torch.bfloat16, device) not in examples
    assert ("dspark.context.slots", torch.int64, device) in examples
    routed = examples[routed_key]
    routed_start = routed.data_ptr()
    routed_end = routed_start + routed.nbytes

    weights = SimpleNamespace(
        shard=SimpleNamespace(rank=0, world_size=1),
        config=SimpleNamespace(text={"hidden_size": hidden, "rms_norm_eps": 1e-6}),
        draft=SimpleNamespace(
            main_projection=SimpleNamespace(out_features=hidden),
            main_norm=torch.ones(hidden, dtype=torch.bfloat16),
            context_kv=SimpleNamespace(out_features=512 * 3),
            layers=tuple(SimpleNamespace(attention={"kv_norm": torch.ones(512, dtype=torch.bfloat16)}) for _ in range(3)),
        ),
    )
    pool = SimpleNamespace(window=lambda idx, draft=True: torch.zeros((4, 128 * 528), dtype=torch.uint8))
    seen.append({})
    dspark.PreparedContext(
        weights,
        torch.zeros((128, 3 * hidden), dtype=torch.bfloat16),
        Metadata.allocate(128, 1, 4, "cpu"),
        pool,
        session=None,
        name="ctx.routed",
        workspace=None,
        examples=examples,
    )
    rec = seen[-1]
    ptrs = sorted((rec["main"], rec["main_norm"], rec["kv"], rec["normalized"]))
    assert all(routed_start <= ptr < routed_end for ptr in ptrs)
    assert len(set(ptrs)) == 4
    assert ptrs[0] == routed_start
    assert rec["slots"] == examples[("dspark.context.slots", torch.int64, device)].data_ptr()

    # A routed role backed by a nonzero-offset view into a larger parent arena
    # must reuse only that view's span, never the parent prefix.
    parent = torch.zeros(4096 * 2 + routed.numel(), dtype=torch.bfloat16)
    shifted = parent[4096 : 4096 + routed.numel()].view(routed.shape)
    examples[routed_key] = shifted
    shifted_start = shifted.data_ptr()
    shifted_end = shifted_start + shifted.nbytes
    seen.append({})
    dspark.PreparedContext(
        weights,
        torch.zeros((128, 3 * hidden), dtype=torch.bfloat16),
        Metadata.allocate(128, 1, 4, "cpu"),
        pool,
        session=None,
        name="ctx.routed.offset",
        workspace=None,
        examples=examples,
    )
    shifted_ptrs = sorted((seen[-1]["main"], seen[-1]["main_norm"], seen[-1]["kv"], seen[-1]["normalized"]))
    assert all(shifted_start <= ptr < shifted_end for ptr in shifted_ptrs)
    assert len(set(shifted_ptrs)) == 4
    assert shifted_ptrs[0] == shifted_start


def test_prepare_rank_shares_metadata_examples_and_bounds_full4k_candidates(monkeypatch, tmp_path):
    import contextlib
    import json

    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters

    (tmp_path / "config.json").write_text(json.dumps({}))
    params = DeepSeek41Parameters(
        dp_ep=False,
        max_concurrency=16,
        prefill_chunk=4096,
        packed_prefill=True,
        wide_packed_prefill=True,
        full_4k_packed_prefill=True,
        speculation=None,
    )
    cfg = bootstrap.PreparationConfig(parameters=params, devices=(0, 1, 2, 3))

    scratch_calls: list[dict] = []
    meta_examples_seen: list[object] = []
    factory_meta_examples: list[object] = []

    class _FakeScratch:
        logits_dtype = torch.float32

        @staticmethod
        def allocate(*args, **kwargs):
            scratch_calls.append({"args": args, **kwargs})
            return SimpleNamespace(rows=lambda *a, **kw: SimpleNamespace())

    class _FakeTiered:
        packer = None
        shares_resident_slabs = False
        uses_canonical_w4a8_atoms = False

        @staticmethod
        def configure(*args, **kwargs):
            return _FakeTiered()

        def bind_weights(self, *args, **kwargs):
            pass

        def register_buffers(self, buffers):
            pass

        def close(self):
            pass

        def identity_fields(self):
            return {}

        def resources(self):
            return ()

        def close_resources(self):
            return ()

        def zero_ranges(self):
            return ()

    class _ReachedTune(RuntimeError):
        pass

    class _FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def register_benchmark_resource(self, *args, **kwargs):
            pass

        def register_scratch(self, arena):
            pass

        def tune(self, **kwargs):
            raise _ReachedTune()

    fake_model_cfg = SimpleNamespace(
        text={
            "hidden_size": 5120,
            "n_routed_experts": 384,
            "num_experts_per_tok": 6,
            "candidate_source_layer_id": 20,
            "index_n_heads": 32,
        },
        decoder_start=20,
        draft=None,
    )
    fake_weights = SimpleNamespace(
        config=fake_model_cfg,
        allocated_bytes=0,
        vision=None,
        draft=None,
        steering=None,
        replicated_attention=None,
        narrow=None,
    )
    fake_tables = SimpleNamespace(
        buffers=dict,
        prefetch_mailboxes={},
        events=lambda: (),
        resident_catalog=lambda: None,
    )
    fake_pool = SimpleNamespace(
        backing=torch.zeros(1),
        memory_capacity=torch.tensor([1]),
        clear_for_preparation=lambda: None,
    )
    core_storage = SimpleNamespace(
        transient=lambda **kw: contextlib.nullcontext(),
        host_allocate=lambda *a, **kw: SimpleNamespace(device_view=torch.zeros(1), host_view=torch.zeros(1)),
        peer_storage=SimpleNamespace(owned={}),
        graph_pool=SimpleNamespace(id=0),
    )

    cpu = torch.device("cpu")
    monkeypatch.setattr(bootstrap.torch, "device", lambda *a, **kw: cpu)
    monkeypatch.setattr(bootstrap.torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(bootstrap.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(bootstrap.torch.cuda, "memory_allocated", lambda dev=None: 0)
    monkeypatch.setattr(bootstrap, "inspect_indexed_checkpoint", lambda snap: SimpleNamespace(metadata_path=tmp_path, snapshot=tmp_path, shards=()))
    monkeypatch.setattr("hyperflare_recipes.components.model.validate_max_position_embeddings", lambda *a, **kw: None)
    monkeypatch.setattr("hyperflare_recipes.components.tiered_moe_offload.TieredMoeAttachment", _FakeTiered)
    monkeypatch.setattr("hyperflare_recipes.recipes.deepseek41.trellismx.resolve_trellismx_source", lambda *a, **kw: None)
    monkeypatch.setattr("hyperflare_recipes.recipes.deepseek41.trellismx.trellismx_predictor_model_tag", lambda src: None)
    monkeypatch.setattr(bootstrap, "ModelWeights", SimpleNamespace(load=lambda *a, **kw: fake_weights))
    monkeypatch.setattr(bootstrap, "Tables", SimpleNamespace(prepare=lambda *a, **kw: fake_tables))
    monkeypatch.setattr(bootstrap, "continuation_layout", lambda *a, **kw: SimpleNamespace(snapshot_capacity=lambda b: 1, row_bytes=16))
    monkeypatch.setattr(bootstrap, "page_bytes", lambda c: 16)
    monkeypatch.setattr(bootstrap, "virtual_device_memory", lambda *a, **kw: 1 << 30)
    monkeypatch.setattr(bootstrap, "ContinuationPool", SimpleNamespace(allocate=lambda *a, **kw: fake_pool))
    monkeypatch.setattr(bootstrap, "DeviceRequestState", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(grammar_mask=torch.zeros(1), pending_token=torch.zeros(1))))
    monkeypatch.setattr(bootstrap, "BatchInputs", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(buffers=dict)))
    monkeypatch.setattr(bootstrap, "AdmissionBuffers", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(__dataclass_fields__={})))
    monkeypatch.setattr(bootstrap, "StateCommands", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(buffers=dict)))
    monkeypatch.setattr(bootstrap, "CompletionOutputs", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(buffers=dict, zero_ranges=lambda: (), nbytes=0)))
    monkeypatch.setattr(bootstrap, "_collective_runtimes", lambda *a, **kw: (None,) * 5)
    monkeypatch.setattr(bootstrap, "_kv_gather_runtime", lambda *a, **kw: None)
    monkeypatch.setattr(bootstrap, "_context_gather_runtime", lambda *a, **kw: None)
    monkeypatch.setattr(bootstrap, "RecordedPreparationSession", _FakeSession)
    monkeypatch.setattr(bootstrap, "ScratchArena", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(bootstrap, "Scratch", _FakeScratch)
    monkeypatch.setattr(bootstrap, "PromptScoring", SimpleNamespace(allocate=lambda *a, **kw: None))
    monkeypatch.setattr(bootstrap, "_has_terminal_prefill_op", lambda: True)
    monkeypatch.setattr(bootstrap, "PreparedBatch", lambda *a, **kw: object())
    monkeypatch.setattr(bootstrap, "PreparedGeneration", lambda *a, **kw: object())
    monkeypatch.setattr(bootstrap, "PreparedResume", lambda *a, **kw: object())
    monkeypatch.setattr(bootstrap, "PreparedMaintenance", lambda *a, **kw: object())
    monkeypatch.setattr(bootstrap, "release_unused", lambda: None)
    monkeypatch.setattr(bootstrap, "replace", lambda obj, **kw: obj)

    def _record_factories(*args, metadata_examples=None, **kwargs):
        factory_meta_examples.append(metadata_examples)
        return (lambda *fa, **fkw: object(), lambda *fa, **fkw: object())

    def _record_metadata_allocate(*args, examples=None, **kwargs):
        meta_examples_seen.append(examples)
        return SimpleNamespace()

    monkeypatch.setattr(bootstrap, "_forward_factories", _record_factories)
    monkeypatch.setattr(bootstrap, "Metadata", SimpleNamespace(allocate=_record_metadata_allocate))

    with pytest.raises(_ReachedTune):
        bootstrap.prepare_rank(tmp_path, cfg, rank=0, group=None, core_storage=core_storage)

    # Prefill storage must size candidate_tokens to 2048 (not 4096) even with full_4k_packed_prefill=True.
    assert scratch_calls[0]["candidate_tokens"] == 2048
    # Every Metadata.allocate call (solo, packed terminal, packed encoder-only) and _forward_factories
    # must share the exact same metadata_examples dict, cleared before session.tune().
    assert len(meta_examples_seen) > 10
    assert len(factory_meta_examples) == 1
    shared_meta_examples = factory_meta_examples[0]
    assert isinstance(shared_meta_examples, dict)
    assert all(seen_dict is shared_meta_examples for seen_dict in meta_examples_seen)
    assert shared_meta_examples == {}


def test_prepared_decoder_forwards_metadata_examples_to_suffix(monkeypatch):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import decoder
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool
    from ignition.preparation.examples import declaration_tensor

    seen_suffix_examples: list[object] = []

    class _FakeLayer:
        def __init__(self, *args, **kwargs):
            self.has_image_mask = False
            self.pipelined_ffn = False
            self.pipelined_attn = None
            self.boundary = kwargs["boundary"]
            self.engram = None
            self.attention = SimpleNamespace(selectors=[object()], plans=lambda: ())

    class _FakeBoundary:
        def __init__(self, *args, **kwargs):
            pass

    class _FakeVocab:
        def __init__(self, hidden, head, local_logits, output, **kwargs):
            self.output = output

        def functional(self, **kwargs):
            return self

    real_suffix = decoder.PreparedDecoderSuffix

    def _wrapped_suffix(meta, *, window=128, examples=None):
        seen_suffix_examples.append(examples)
        return real_suffix(meta, window=window, examples=examples)

    monkeypatch.setattr(decoder, "PreparedDecoderSuffix", _wrapped_suffix)
    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "PreparedEmbedding", lambda *a, **kw: SimpleNamespace(functional=lambda **kw: None))
    monkeypatch.setattr(decoder, "Rotary", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "PreparedLayer", _FakeLayer)
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", _FakeBoundary)
    monkeypatch.setattr(decoder, "PreparedVocabularyProjection", _FakeVocab)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)

    model_cfg = ModelConfig(
        {
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "sliding_window": 128,
            "rms_norm_eps": 1e-6,
            "candidate_source_layer_id": 20,
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "decoder_start_layer_id": 20,
        },
        {},
    )
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _FakeLayerWeights:
        engram: object
        attention: dict

    pool = ContinuationPool.allocate(model_cfg, 8, 2, "cpu")
    layers = tuple(_FakeLayerWeights(engram=None, attention={}) for _ in range(40))
    weights = SimpleNamespace(
        config=model_cfg,
        draft=None,
        layers=layers,
        shard=TensorParallelShard(0, 4),
        embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
        norm=torch.ones(5120, dtype=torch.bfloat16),
        head=torch.zeros((16, 5120), dtype=torch.bfloat16),
    )

    meta_examples = {}
    declaration_tensor(meta_examples, "metadata.page_table", (16, 10), torch.int32, "cpu").fill_(-1)
    declaration_tensor(meta_examples, "metadata.token_page_table", (4096, 10), torch.int32, "cpu").fill_(-1)
    storage = Scratch.allocate(4096, 16, 1, "cpu", candidate_tokens=2048)
    meta = Metadata.allocate(4096, 16, 10, "cpu", max_query_tokens=256, examples=meta_examples)
    dec = decoder.PreparedDecoder(
        weights,
        None,
        storage.rows(4096, 16),
        meta,
        pool,
        mode="prefill",
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name="packed_4k_suffix_meta",
        workspace=None,
        examples={},
        metadata_examples=meta_examples,
        dp_ep=True,
        ep_runtime=object(),
    )
    assert seen_suffix_examples == [meta_examples]
    assert dec.output_metadata.token_page_table.data_ptr() == meta_examples[
        ("metadata.token_page_table", torch.int32, torch.device("cpu"))
    ].data_ptr()
    assert dec.output_metadata.page_table.data_ptr() == meta_examples[
        ("metadata.page_table", torch.int32, torch.device("cpu"))
    ].data_ptr()

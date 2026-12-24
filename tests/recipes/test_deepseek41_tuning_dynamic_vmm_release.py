# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for DeepSeek V4.1 pre-tuning dynamic VMM release and Wide/Narrow example sharing."""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.examples import declaration_tensor

from hyperflare_recipes.recipes.deepseek41 import bootstrap
from hyperflare_recipes.recipes.deepseek41.config import (
    ModelConfig,
    QUALIFIED_ENCODER_SCHEDULE,
    TEXT_GEOMETRY,
)
from hyperflare_recipes.recipes.deepseek41.pool import (
    PAGE_TOKENS,
    continuation_layout,
    page_bytes,
)


class _FakeCuda:
    def __init__(self, *, fail_on_call: int | None = None):
        self.calls: list[tuple[str, int, int]] = []
        self._fail_on_call = fail_on_call

    def call(self, fn_name: str, addr, size):
        idx = len(self.calls) + 1
        if self._fail_on_call is not None and idx == self._fail_on_call:
            raise RuntimeError(f"injected {fn_name} failure on call #{idx}")
        self.calls.append((fn_name, int(addr.value), int(size.value)))


class _FakeDeviceRegion:
    def __init__(
        self,
        cuda: _FakeCuda,
        *,
        group: str,
        address: int,
        mappings: list[tuple[int, int]],
    ):
        self.cuda = cuda
        self.group = group
        self.address = address
        self.mappings = list(mappings)
        self.nbytes = sum(sz for _, sz in mappings)
        self.grow_calls: list[int] = []

    def grow(self, target_nbytes: int):
        if target_nbytes < self.nbytes:
            raise ValueError("preparation storage cannot shrink")
        if target_nbytes == self.nbytes:
            return
        delta = target_nbytes - self.nbytes
        self.mappings.append((self.address + self.nbytes, delta))
        self.nbytes = target_nbytes
        self.grow_calls.append(target_nbytes)


def test_release_dynamic_regions_filters_groups_and_preserves_expert_pool():
    cuda = _FakeCuda()
    state_rows = _FakeDeviceRegion(
        cuda,
        group="STATE_ROWS",
        address=0x1000_0000,
        mappings=[(0x1000_0000, 1 << 30), (0x5000_0000, 1 << 30)],
    )
    kv_pages = _FakeDeviceRegion(
        cuda,
        group="KV_PAGES",
        address=0x9000_0000,
        mappings=[(0x9000_0000, 800 << 20)],
    )
    expert_pool = _FakeDeviceRegion(
        cuda,
        group="EXPERT_POOL",
        address=0xD000_0000,
        mappings=[(0xD000_0000, 4 << 30)],
    )
    empty_state = _FakeDeviceRegion(
        cuda,
        group="STATE_ROWS",
        address=0xF000_0000,
        mappings=[],
    )
    storage = SimpleNamespace(
        dynamic_regions=[state_rows, kv_pages, expert_pool, empty_state]
    )
    unbacked: list[tuple[object, int]] = []

    bootstrap._release_dynamic_regions(
        storage,
        unbacked,
        groups=bootstrap._TUNING_RELEASE_DYNAMIC_GROUPS,
    )

    assert len(unbacked) == 2
    assert state_rows.nbytes == 0 and state_rows.mappings == []
    assert kv_pages.nbytes == 0 and kv_pages.mappings == []
    # Tiered-MoE EXPERT_POOL must remain mapped and untouched.
    assert expert_pool.nbytes == 4 << 30 and len(expert_pool.mappings) == 1
    assert cuda.calls == [
        ("cuMemUnmap", 0x5000_0000, 1 << 30),
        ("cuMemUnmap", 0x1000_0000, 1 << 30),
        ("cuMemUnmap", 0x9000_0000, 800 << 20),
    ]

    bootstrap._restore_dynamic_regions(unbacked)
    assert unbacked == []
    assert state_rows.nbytes == 2 << 30
    assert state_rows.mappings == [(0x1000_0000, 2 << 30)]
    assert kv_pages.nbytes == 800 << 20
    assert kv_pages.mappings == [(0x9000_0000, 800 << 20)]
    assert expert_pool.grow_calls == []

    # Second restore must be an idempotent no-op.
    bootstrap._restore_dynamic_regions(unbacked)
    assert state_rows.grow_calls == [2 << 30]
    assert kv_pages.grow_calls == [800 << 20]


def test_release_dynamic_regions_default_unmaps_all_for_sm103_compatibility():
    cuda = _FakeCuda()
    reg_a = _FakeDeviceRegion(
        cuda, group="STATE_ROWS", address=0x1000, mappings=[(0x1000, 4096)]
    )
    reg_b = _FakeDeviceRegion(
        cuda, group="OTHER", address=0x4000, mappings=[(0x4000, 8192)]
    )
    storage = SimpleNamespace(dynamic_regions=[reg_a, reg_b])
    unbacked: list[tuple[object, int]] = []

    bootstrap._release_dynamic_regions(storage, unbacked)
    assert len(unbacked) == 2
    assert reg_a.nbytes == 0 and reg_b.nbytes == 0

    bootstrap._restore_dynamic_regions(unbacked)
    assert reg_a.nbytes == 4096 and reg_b.nbytes == 8192


def test_release_dynamic_regions_rolls_back_on_partial_unmap_failure():
    # Fail on the 2nd cuMemUnmap (kv_pages) after state_rows has already been unmapped.
    cuda = _FakeCuda(fail_on_call=2)
    state_rows = _FakeDeviceRegion(
        cuda, group="STATE_ROWS", address=0x1000, mappings=[(0x1000, 64 << 20)]
    )
    kv_pages = _FakeDeviceRegion(
        cuda, group="KV_PAGES", address=0x2000, mappings=[(0x2000, 32 << 20)]
    )
    storage = SimpleNamespace(dynamic_regions=[state_rows, kv_pages])
    unbacked: list[tuple[object, int]] = []

    with pytest.raises(RuntimeError, match="injected cuMemUnmap failure"):
        bootstrap._release_dynamic_regions(
            storage,
            unbacked,
            groups=bootstrap._TUNING_RELEASE_DYNAMIC_GROUPS,
        )

    # Both regions must be restored to their original backed sizes and unbacked cleared.
    assert unbacked == []
    assert state_rows.nbytes == 64 << 20
    assert kv_pages.nbytes == 32 << 20
    assert state_rows.grow_calls == [64 << 20]
    assert kv_pages.grow_calls == []


def test_release_dynamic_regions_handles_none_or_mock_core_storage():
    unbacked: list[tuple[object, int]] = []
    bootstrap._release_dynamic_regions(
        None, unbacked, groups=bootstrap._TUNING_RELEASE_DYNAMIC_GROUPS
    )
    bootstrap._release_dynamic_regions(
        SimpleNamespace(), unbacked, groups=bootstrap._TUNING_RELEASE_DYNAMIC_GROUPS
    )
    assert unbacked == []


def test_prepare_rank_wires_dynamic_vmm_release_guarded_restore_and_shared_narrow_examples():
    bootstrap_path = Path(inspect.getsourcefile(bootstrap))
    src = bootstrap_path.read_text()
    tree = ast.parse(src)

    prepare_rank_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "prepare_rank"
    )
    fn_src = ast.get_source_segment(src, prepare_rank_fn)
    assert fn_src is not None

    # 1. Wide and narrow share the same `examples` dict (no separate `narrow_examples = {}`).
    assert "narrow_examples = examples" in fn_src
    assert "narrow_examples = {}" not in fn_src

    # 2. `continuations` benchmark-resource restore callback guards on `not unbacked_dynamic`.
    assert "def _clear_pool_if_backed():" in fn_src
    assert (
        'session.register_benchmark_resource("continuations", pool, restore=_clear_pool_if_backed)'
        in fn_src
    )

    # 3. Dynamic KV/state release occurs before `session.tune(...)`, and restore runs in both
    #    `materialize()` (before `pool.clear_for_preparation()`) and `finally:`.
    release_idx = fn_src.index("_release_dynamic_regions(")
    tune_idx = fn_src.index("tuning = session.tune(")
    assert release_idx < tune_idx
    assert "groups=_TUNING_RELEASE_DYNAMIC_GROUPS" in fn_src

    mat_fn = next(
        node
        for node in ast.walk(prepare_rank_fn)
        if isinstance(node, ast.FunctionDef) and node.name == "materialize"
    )
    mat_src = ast.get_source_segment(src, mat_fn)
    assert mat_src is not None
    assert mat_src.index("_restore_dynamic_regions(unbacked_dynamic)") < mat_src.index(
        "pool.clear_for_preparation()"
    )

    try_nodes = [
        node for node in ast.walk(prepare_rank_fn) if isinstance(node, ast.Try)
    ]
    matching_finally = [
        node
        for node in try_nodes
        if node.finalbody
        and "_restore_dynamic_regions(unbacked_dynamic)"
        in ast.unparse(node.finalbody[0])
    ]
    assert len(matching_finally) == 1

    # 4. Standard DP-EP DSpark aliases decoder_storage.logits to local_logits (only DFly2 needs
    #    a disjoint expanded buffer); narrow VP decoder omits unused full-vocab scratch.logits;
    #    metadata.token_page_table uses physical speculative token counts instead of logical samples.
    assert "if private_dp_ep_logits and config.is_dfly2:" in fn_src
    assert (
        "full_logits_rows=0 if config.narrow_vocabulary_parallel_sampling else None"
        in fn_src
    )
    assert "wide_metadata_spec_tokens = (" in fn_src
    assert "verification_samples=wide_metadata_spec_tokens" in fn_src
    assert "narrow_verification_samples=narrow_metadata_spec_tokens" in fn_src
    assert "~2.85 GiB" not in fn_src


def test_max_speculative_metadata_tokens_bounds_sa16_and_preserves_wide_proposals():
    # SA-16 (`split_speculative_drafts=5`, `sa_extension_depth=10`): logical verification_samples
    # is 256 * 16 = 4096, but physical Metadata.allocate token rows cap at 1536.
    sa16_packed = ((1, 6), (8, 48), (32, 192), (128, 768), (256, 1536))
    sa16_split = ((1, 16), (8, 128), (32, 512), (128, 1536), (256, 1536))
    wide_sa16 = bootstrap._max_speculative_metadata_tokens(
        speculative_shapes=((1, 1), (32, 1), (256, 1)),
        packed_speculative_shapes=sa16_packed,
        split_packed_speculative_shapes=sa16_split,
        draft_tokens=5,
        draft_block_size=5,
        is_dfly2=False,
        speculative_schedule="split",
        split_speculative_drafts=5,
    )
    assert wide_sa16 == 1536

    # Narrow SA-16 (`narrow_max_batch=32`, logical narrow_verification_samples = 512): caps at 192.
    narrow_sa16 = bootstrap._max_speculative_metadata_tokens(
        speculative_shapes=((1, 1), (32, 1)),
        packed_speculative_shapes=((1, 6), (32, 192)),
        split_packed_speculative_shapes=((1, 16), (12, 192), (32, 192)),
        draft_tokens=5,
        draft_block_size=5,
        is_dfly2=False,
        speculative_schedule="split",
        split_speculative_drafts=5,
    )
    assert narrow_sa16 == 192

    # Without 4K packed prefill, SA-16 metadata.token_page_table drops 4096 -> 1536 (-80 MiB).
    rows_no_packed_prefill = bootstrap._max_metadata_token_page_table_rows(
        packed_prefill_max_tokens=0,
        packed_encoder_prefill_shapes=(),
        decode_tokens=1536,
        verification_samples=wide_sa16,
        dp_ep_narrow_enabled=True,
        narrow_decode_tokens=192,
        narrow_verification_samples=narrow_sa16,
        max_narrow_packed_prefill_tokens=0,
    )
    assert rows_no_packed_prefill == 1536
    assert (4096 - rows_no_packed_prefill) * 8192 * 4 == 80 * (1 << 20)

    # Fused width-8 with packed_tokens=1536 still allocates proposal256x8 (2048 rows) safely.
    fused_w8 = bootstrap._max_speculative_metadata_tokens(
        speculative_shapes=((256, 1),),
        packed_speculative_shapes=((256, 1536),),
        draft_tokens=7,
        draft_block_size=7,
        is_dfly2=False,
        speculative_schedule="fused",
        split_speculative_drafts=0,
    )
    assert fused_w8 == 2048

    # Width-1-only (draft_tokens=0) preserves batch width.
    assert (
        bootstrap._max_speculative_metadata_tokens(
            speculative_shapes=((1, 1), (64, 1), (256, 1)),
            packed_speculative_shapes=(),
            draft_tokens=0,
        )
        == 256
    )


def test_sa16_and_nosa_catalog_prep_logits_savings_exact():
    """Exact byte accounting for DP-EP decoder_storage.logits & narrow VP scratch.logits cuts."""
    vocab = 129_280
    fp32 = 4
    mib = 1 << 20

    # Wide decoder_storage.logits (1536 rows No-SA / 4096 rows SA-16) aliased to local_logits.
    assert 1536 * vocab * fp32 == int(757.5 * mib)
    assert 4096 * vocab * fp32 == 2020 * mib

    # Narrow VP decoder_storage full_logits_rows=0 avoids growing scratch.logits past narrow prefill
    # (192 -> 32 rows = 78.9 MiB No-SA; 512 -> 32 rows = 236.7 MiB SA-16; full 94.7 / 252.5 MiB).
    assert 192 * vocab * fp32 == 99_287_040
    assert 512 * vocab * fp32 == 264_765_440
    assert (192 - 32) * vocab * fp32 == 82_739_200  # 78.91 MiB
    assert (512 - 32) * vocab * fp32 == 248_217_600  # 236.72 MiB


def test_shared_examples_reuses_wide_backing_for_narrow_declarations():
    examples: dict = {}
    device = torch.device("cpu")
    draft_cfg = SimpleNamespace(layers=2, target_layers=(28, 36))

    # Wide pre-seed (`output_world=1`, `prefill=4096`, `cp4=16384`).
    bootstrap._preseed_decoder_suffix_examples(
        examples,
        prefill_capacities=(128, 256, 512, 1024, 2048, 4096),
        packed_prefill_shapes=(),
        decoder_start=20,
        output_world=1,
        world_size=4,
        device=device,
        draft_config=draft_cfg,
        hidden_size=512,
        index_n_heads=8,
        max_indexer_rows=256,
        cp_prefill_catalog={4: (1024,)},
        compress_ratios=(0, 0, 2, 1),
        has_engram=True,
        max_ep_routed_tokens=512,
        preseed_window_cache=True,
    )
    wide_query = declaration_tensor(
        examples, "attn.query", (256, 64, 32), torch.bfloat16, device
    )
    wide_idx = (
        examples[("mxfp4_indexer.packed", torch.uint8, device)].untyped_storage()._cdata
    )
    wide_ctx = (
        examples[("dspark.context.projected", torch.bfloat16, device)]
        .untyped_storage()
        ._cdata
    )
    wide_comp = (
        examples[("compressor.output", torch.bfloat16, device)].untyped_storage()._cdata
    )

    # Narrow pre-seed (`output_world=4`, smaller TP4 shapes) sharing the exact same `examples` dict.
    narrow_examples = examples
    bootstrap._preseed_decoder_suffix_examples(
        narrow_examples,
        prefill_capacities=(128, 256, 512, 1024, 2048, 4096),
        packed_prefill_shapes=(),
        decoder_start=20,
        output_world=4,
        world_size=4,
        device=device,
        draft_config=draft_cfg,
        hidden_size=512,
        index_n_heads=8,
        max_indexer_rows=256,
        preseed_window_cache=False,
    )
    narrow_query = declaration_tensor(
        narrow_examples, "attn.query", (256, 16, 32), torch.bfloat16, device
    )

    # Every shared declaration reuses Wide's exact backing storage at 0 extra bytes.
    assert narrow_query.untyped_storage()._cdata == wide_query.untyped_storage()._cdata
    assert (
        examples[("mxfp4_indexer.packed", torch.uint8, device)].untyped_storage()._cdata
        == wide_idx
    )
    assert (
        examples[("dspark.context.projected", torch.bfloat16, device)]
        .untyped_storage()
        ._cdata
        == wide_ctx
    )
    assert (
        examples[("compressor.output", torch.bfloat16, device)].untyped_storage()._cdata
        == wide_comp
    )
    # `output_world`-keyed auxiliary sub-dicts stay cleanly separated between Wide (1) and Narrow (4).
    assert ("decoder.auxiliary_examples", 1, device) in examples
    assert ("decoder.auxiliary_examples", 4, device) in examples


def test_deepseek41_c1024_dynamic_vmm_release_savings_exact():
    """Verify exact C1024 (`slots=256/rank`, `CP4 16384`) dynamic VMM bytes released during tuning."""
    cfg = ModelConfig(
        {**TEXT_GEOMETRY, **QUALIFIED_ENCODER_SCHEDULE},
        {},
        draft_override=SimpleNamespace(layers=3),
    )
    slots = 256
    prefill_input_tokens = 16384
    backed_slots = 1 + slots + slots
    pages = (prefill_input_tokens + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots

    layout = continuation_layout(cfg, dspark=True)
    state_rows_bytes = backed_slots * layout.row_bytes
    kv_pages_bytes = pages * page_bytes(cfg)
    total_released = state_rows_bytes + kv_pages_bytes

    assert layout.row_bytes == 3_043_840
    assert page_bytes(cfg) == 113_920
    assert (
        state_rows_bytes == 513 * 3_043_840
    )  # 1,489.15 MiB (1,490 MiB at 2 MiB VMM granularity)
    assert (
        kv_pages_bytes == 640 * 113_920
    )  # 69.53 MiB (~76 MiB across 8 VMM page regions)
    assert (
        total_released == 1_634_398_720
    )  # 1,558.68 MiB logical (~1,566 MiB VMM-aligned)

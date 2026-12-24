# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for dynamic hot-expert shadow replication in PreparedEpAllToAll."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import hyperflare_recipes.components.collectives as collectives_mod


class _FakeShadowRuntime:
    def __init__(
        self,
        *,
        world_size: int = 4,
        max_local_tokens: int = 8,
        hidden_size: int = 128,
        local_experts: int = 8,
        topk: int = 4,
        support_shadow: bool = True,
        support_prime_with_shadow: bool = True,
    ):
        self.world_size = world_size
        self.max_local_tokens = max_local_tokens
        self.local_experts = local_experts
        self.total_experts = world_size * local_experts
        self.device = torch.device("cpu")
        max_ep = world_size * max_local_tokens
        self._ep_values = torch.zeros((max_ep, hidden_size), dtype=torch.bfloat16)
        self._ep_topk_ids = torch.full((max_ep, topk), -1, dtype=torch.int32)
        self._ep_topk_weights = torch.zeros((max_ep, topk), dtype=torch.float32)
        self._ep_valid_tokens = torch.zeros((1,), dtype=torch.int32)
        self.prime_calls: list[dict[str, object]] = []
        self.dispatch_calls: list[dict[str, object]] = []

        if support_shadow:
            self.dispatch_start = self._dispatch_start_with_shadow
        else:
            self.dispatch_start = self._dispatch_start_legacy

        if support_prime_with_shadow:
            self.prime = self._prime_with_shadow
        else:
            self.prime = self._prime_legacy

    def _prime_with_shadow(
        self, *, has_addend: bool = True, with_shadow_map: bool = False
    ) -> None:
        self.prime_calls.append(
            {"has_addend": has_addend, "with_shadow_map": with_shadow_map}
        )

    def _prime_legacy(self, *, has_addend: bool = True) -> None:
        self.prime_calls.append({"has_addend": has_addend})

    def _dispatch_start_with_shadow(
        self,
        x,
        topk_ids,
        topk_weights,
        *,
        live_local_tokens=None,
        max_local_tokens=None,
        shadow_local_expert_id=None,
    ) -> None:
        self.dispatch_calls.append(
            {
                "x": x,
                "topk_ids": topk_ids,
                "topk_weights": topk_weights,
                "live_local_tokens": live_local_tokens,
                "max_local_tokens": max_local_tokens,
                "shadow_local_expert_id": shadow_local_expert_id,
            }
        )

    def _dispatch_start_legacy(
        self,
        x,
        topk_ids,
        topk_weights,
        *,
        live_local_tokens=None,
        max_local_tokens=None,
    ) -> None:
        self.dispatch_calls.append(
            {
                "x": x,
                "topk_ids": topk_ids,
                "topk_weights": topk_weights,
                "live_local_tokens": live_local_tokens,
                "max_local_tokens": max_local_tokens,
            }
        )


def test_shadow_capability_detection_distinguishes_legacy_and_shadow_runtimes() -> None:
    shadow_rt = _FakeShadowRuntime(support_shadow=True)
    legacy_rt = _FakeShadowRuntime(support_shadow=False)

    assert collectives_mod._ep_runtime_supports_shadow(shadow_rt) is True
    assert collectives_mod._ep_runtime_supports_shadow(legacy_rt) is False
    assert collectives_mod._ep_runtime_supports_shadow(None) is False
    assert collectives_mod._ep_cls_supports_shadow(None) is False

    class _ShadowCls:
        def dispatch_start(
            self, x, ids, w, *, live_local_tokens=None, shadow_local_expert_id=None
        ):
            pass

    class _LegacyCls:
        def dispatch_start(self, x, ids, w, *, live_local_tokens=None):
            pass

    assert collectives_mod._ep_cls_supports_shadow(_ShadowCls) is True
    assert collectives_mod._ep_cls_supports_shadow(_LegacyCls) is False


def test_prepared_ep_all_to_all_binds_shadow_table_primes_and_routes_dispatch() -> None:
    rt = _FakeShadowRuntime(support_shadow=True, support_prime_with_shadow=True)
    shadow = torch.full((32,), -1, dtype=torch.int32)
    shadow[1] = 8
    shadow[2] = 9

    ep = collectives_mod.PreparedEpAllToAll(
        rt,
        max_local_tokens=8,
        hidden_size=128,
        topk=4,
        dispatch_codec="bf16",
        has_addend=True,
        shadow_local_expert_id=shadow,
    )
    assert ep.supports_shadow is True
    assert ep.shadow_local_expert_id is shadow
    assert rt.prime_calls == [{"has_addend": True, "with_shadow_map": True}]

    x = torch.zeros((8, 128), dtype=torch.bfloat16)
    ids = torch.zeros((8, 4), dtype=torch.int32)
    w = torch.full((8, 4), 0.25, dtype=torch.float32)

    pending = ep.start_dispatch(x, ids, w)
    assert len(pending) == 5
    assert len(rt.dispatch_calls) == 1
    assert rt.dispatch_calls[0]["shadow_local_expert_id"] is shadow

    # In-place hot-expert table updates reuse the same bound tensor without recapture.
    shadow[3] = 10
    ep.start_dispatch(x, ids, w)
    assert len(rt.dispatch_calls) == 2
    assert rt.dispatch_calls[1]["shadow_local_expert_id"] is shadow
    assert int(rt.dispatch_calls[1]["shadow_local_expert_id"][3].item()) == 10


def test_prepared_ep_all_to_all_preserves_legacy_dispatch_when_shadow_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = _FakeShadowRuntime(support_shadow=False, support_prime_with_shadow=False)
    ep = collectives_mod.PreparedEpAllToAll(
        rt,
        max_local_tokens=8,
        hidden_size=128,
        topk=4,
        dispatch_codec="bf16",
        has_addend=True,
    )
    assert ep.supports_shadow is False
    assert ep.shadow_local_expert_id is None
    assert rt.prime_calls == [{"has_addend": True}]

    seen: list[str] = []
    orig_base = collectives_mod._ep_dispatch_start
    monkeypatch.setattr(
        collectives_mod,
        "_ep_dispatch_start",
        lambda *args: (seen.append("base"), orig_base(*args)),
    )
    monkeypatch.setattr(
        collectives_mod,
        "_ep_dispatch_start_shadow",
        lambda *args: seen.append("shadow"),
    )

    x = torch.zeros((8, 128), dtype=torch.bfloat16)
    ids = torch.zeros((8, 4), dtype=torch.int32)
    w = torch.full((8, 4), 0.25, dtype=torch.float32)

    ep.start_dispatch(x, ids, w)
    assert seen == ["base"]
    assert len(rt.dispatch_calls) == 1
    assert "shadow_local_expert_id" not in rt.dispatch_calls[0]

    # Passing a shadow table to a legacy runtime fails closed.
    shadow = torch.full((32,), -1, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="shadow_local_expert_id"):
        ep.start_dispatch(x, ids, w, shadow_local_expert_id=shadow)


def test_prepared_ep_all_to_all_shadow_validation_and_async_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy_rt = _FakeShadowRuntime(support_shadow=False)
    with pytest.raises(RuntimeError, match="shadow_local_expert_id"):
        collectives_mod.PreparedEpAllToAll(
            legacy_rt,
            max_local_tokens=8,
            hidden_size=128,
            topk=4,
            dispatch_codec="bf16",
            shadow_local_expert_id=torch.full((32,), -1, dtype=torch.int32),
        )

    rt = _FakeShadowRuntime(support_shadow=True)
    for bad, exc, match in [
        ([-1] * 32, TypeError, "torch.Tensor"),
        (torch.full((32,), -1, dtype=torch.int64), ValueError, "torch.int32"),
        (torch.full((16,), -1, dtype=torch.int32), ValueError, "shape"),
        (torch.full((64,), -1, dtype=torch.int32)[::2], ValueError, "contiguous"),
    ]:
        with pytest.raises(exc, match=match):
            collectives_mod.PreparedEpAllToAll(
                rt,
                max_local_tokens=8,
                hidden_size=128,
                topk=4,
                dispatch_codec="bf16",
                shadow_local_expert_id=bad,  # type: ignore[arg-type]
            )

    # Dynamic per-call shadow table on an async auxiliary stream is snapshotted.
    class _FakeFlareOps:
        def __init__(self):
            self.calls: list[torch.Tensor] = []

        def snapshot(self, tensor: torch.Tensor) -> torch.Tensor:
            self.calls.append(tensor)
            return tensor.clone()

    fake_flare = _FakeFlareOps()
    monkeypatch.setattr(collectives_mod.torch, "ops", SimpleNamespace(flare=fake_flare))
    started_shadows: list[torch.Tensor] = []
    monkeypatch.setattr(
        collectives_mod,
        "_ep_dispatch_start_shadow",
        lambda *args: started_shadows.append(args[3]),
    )
    monkeypatch.setattr(collectives_mod, "order_barrier", lambda *args: None)

    ep = collectives_mod.PreparedEpAllToAll(
        rt,
        max_local_tokens=8,
        hidden_size=128,
        topk=4,
        dispatch_codec="bf16",
    )
    ep.stream_handle = 2
    ep.handoff_ev = SimpleNamespace(handle=11)
    ep.done_ev = SimpleNamespace(handle=13)

    x = torch.zeros((8, 128), dtype=torch.bfloat16)
    ids = torch.zeros((8, 4), dtype=torch.int32)
    w = torch.full((8, 4), 0.25, dtype=torch.float32)
    dyn_shadow = torch.full((32,), -1, dtype=torch.int32)
    ep.start_dispatch(x, ids, w, shadow_local_expert_id=dyn_shadow)

    assert len(fake_flare.calls) == 1
    assert fake_flare.calls[0] is dyn_shadow
    assert started_shadows[0] is not dyn_shadow
    assert torch.equal(started_shadows[0], dyn_shadow)

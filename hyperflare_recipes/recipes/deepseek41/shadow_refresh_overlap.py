# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Plan elastic DeepSeek V4.1 shadow-refresh P2P copies overlapped with serving steps.

Ember's lockstep shadow refresh (`crates/ember-cli/src/dual_mode/shadow_refresh.rs`,
`shadow_eplb.rs`) applies one refresh in four phases: Phase 0b quiesces every occupied
shadow slot that a copy overwrites, Phase 1 enqueues all cross-rank expert copies on each
destination rank's `shadow_stream`, Phase 2 waits for the copies to become HBM-visible,
and Phase 3 publishes the redirect tables.  This module is a pure-stdlib planner for the
transition between two per-layer/per-rank shadow slot layouts (for example uniform ``k4``
to a heterogeneous ``shadow_experts`` allocation):

* It derives the exact cross-rank copy set from slot deltas, mapping each newly resident
  global expert to its native owner rank and native slot (``interleaved`` or ``contiguous``
  EP layout), and marks only overwritten occupied target slots for Phase-0b quiesce.
* It models each destination rank's copies as serialized work on that rank's shadow stream
  (ranks copy in parallel, matching Ember's per-destination `CudaShadowP2pBackend`), using
  the same ``18,800,656 B`` expert payload and ``27 GB/s`` PCIe P2P floor as Ember's
  ``DSV41_EXPERT_MXFP4_BYTES`` / ``DEFAULT_PCIE_P2P_BANDWIDTH_BPS``, with per-copy ceil
  microseconds matching ``estimated_swap_us_for_bytes``.
* It assigns copy completion to a sequence of serving step compute windows: copies that
  finish during a step are hidden behind that step's compute, and redirect-table publication
  happens at the next step boundary after the all-rank copy barrier.  Copies extending past
  the supplied step windows are reported as an exposed tail.

This is planning/accounting only: it changes no runtime code, graph, ABI, or uploaded bytes.
"""

from __future__ import annotations

from collections.abc import Sequence

LAYERS = 40
DEFAULT_WORLD_SIZE = 4
DEFAULT_TOTAL_EXPERTS = 384
DEFAULT_PER_EXPERT_BYTES = 18_800_656
DEFAULT_P2P_BANDWIDTH_BPS = 27_000_000_000
EXPERT_LAYOUTS = ("interleaved", "contiguous")

Slot = int | None


def _require_int(value: object, name: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}, got {value}")
    return value


def _require_sequence(value: object, name: str) -> Sequence:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence, got {type(value).__name__}")
    return value


def native_expert_position(
    global_expert: int,
    *,
    world_size: int = DEFAULT_WORLD_SIZE,
    total_experts: int = DEFAULT_TOTAL_EXPERTS,
    expert_layout: str = "interleaved",
) -> tuple[int, int]:
    """Return ``(owner_rank, native_slot)`` for a routed global expert.

    Matches Ember ``native_expert_owner_and_slot`` and the recipe weight loader's EP
    layout: interleaved assigns ``global_expert % world_size`` as owner and
    ``global_expert // world_size`` as the owner-local native slot; contiguous assigns
    ``global_expert // local_experts`` and ``global_expert % local_experts``.
    """
    if expert_layout not in EXPERT_LAYOUTS:
        raise ValueError(f"expert_layout must be one of {EXPERT_LAYOUTS}, got {expert_layout!r}")
    world_size = _require_int(world_size, "world_size", minimum=2)
    total_experts = _require_int(total_experts, "total_experts", minimum=1)
    if total_experts % world_size != 0:
        raise ValueError(
            f"total_experts ({total_experts}) must be divisible by world_size ({world_size})"
        )
    global_expert = _require_int(
        global_expert, "global_expert", minimum=0, maximum=total_experts - 1
    )
    local_experts = total_experts // world_size
    if expert_layout == "interleaved":
        return global_expert % world_size, global_expert // world_size
    owner = global_expert // local_experts
    return owner, global_expert - owner * local_experts


def estimated_transfer_us(nbytes: int, bandwidth_bps: int) -> int:
    """Ceiling copy time in microseconds, matching Ember ``estimated_swap_us_for_bytes``."""
    nbytes = _require_int(nbytes, "nbytes", minimum=0)
    bandwidth_bps = _require_int(bandwidth_bps, "bandwidth_bps", minimum=1)
    return (nbytes * 1_000_000 + bandwidth_bps - 1) // bandwidth_bps


def _normalize_slot_layers(
    raw: object,
    name: str,
    *,
    world_size: int,
    total_experts: int,
    expert_layout: str,
) -> tuple[tuple[tuple[Slot, ...], ...], ...]:
    layers_raw = _require_sequence(raw, name)
    if not layers_raw:
        raise ValueError(f"{name} must contain at least one layer")
    layers: list[tuple[tuple[Slot, ...], ...]] = []
    for layer_idx, layer_raw in enumerate(layers_raw):
        ranks_raw = _require_sequence(layer_raw, f"{name}[{layer_idx}]")
        if len(ranks_raw) != world_size:
            raise ValueError(
                f"{name}[{layer_idx}] must contain {world_size} ranks, got {len(ranks_raw)}"
            )
        ranks: list[tuple[Slot, ...]] = []
        for rank, slots_raw in enumerate(ranks_raw):
            slots_seq = _require_sequence(slots_raw, f"{name}[{layer_idx}][{rank}]")
            seen: set[int] = set()
            slots: list[Slot] = []
            for slot_idx, global_expert in enumerate(slots_seq):
                if global_expert is None:
                    slots.append(None)
                    continue
                if isinstance(global_expert, bool) or not isinstance(global_expert, int):
                    raise ValueError(
                        f"{name}[{layer_idx}][{rank}][{slot_idx}] must be an expert id or None, "
                        f"got {global_expert!r}"
                    )
                if not 0 <= global_expert < total_experts:
                    raise ValueError(
                        f"{name}[{layer_idx}][{rank}][{slot_idx}] expert {global_expert} "
                        f"out of range [0, {total_experts})"
                    )
                owner, _ = native_expert_position(
                    global_expert,
                    world_size=world_size,
                    total_experts=total_experts,
                    expert_layout=expert_layout,
                )
                if owner == rank:
                    raise ValueError(
                        f"{name}[{layer_idx}][{rank}][{slot_idx}] selects native expert "
                        f"{global_expert} owned by rank {rank}"
                    )
                if global_expert in seen:
                    raise ValueError(
                        f"{name}[{layer_idx}][{rank}] contains duplicate expert {global_expert}"
                    )
                seen.add(global_expert)
                slots.append(global_expert)
            ranks.append(tuple(slots))
        layers.append(tuple(ranks))
    return tuple(layers)


def _normalize_step_durations(step_durations_us: int | Sequence[int]) -> tuple[int, ...]:
    if isinstance(step_durations_us, bool):
        raise ValueError("step_durations_us must be a positive integer or sequence of positive integers")
    if isinstance(step_durations_us, int):
        return (_require_int(step_durations_us, "step_durations_us", minimum=1),)
    raw_steps = _require_sequence(step_durations_us, "step_durations_us")
    if not raw_steps:
        raise ValueError("step_durations_us must contain at least one step")
    return tuple(
        _require_int(duration, f"step_durations_us[{idx}]", minimum=1)
        for idx, duration in enumerate(raw_steps)
    )


def plan_shadow_refresh_overlap(
    source_slots: Sequence[Sequence[Sequence[Slot]]],
    target_slots: Sequence[Sequence[Sequence[Slot]]],
    *,
    step_durations_us: int | Sequence[int],
    world_size: int = DEFAULT_WORLD_SIZE,
    total_experts: int = DEFAULT_TOTAL_EXPERTS,
    expert_layout: str = "interleaved",
    per_expert_bytes: int = DEFAULT_PER_EXPERT_BYTES,
    p2p_bandwidth_bps: int = DEFAULT_P2P_BANDWIDTH_BPS,
) -> dict[str, object]:
    """Plan the refresh copy operations from ``source_slots`` to ``target_slots``.

    ``source_slots`` and ``target_slots`` are ``[layer][rank][slot]`` sequences of global
    expert IDs (or ``None`` for an empty slot).  Each layer/rank shadow bank must contain
    distinct strictly-remote experts for its rank under the configured EP layout.
    ``step_durations_us`` is one compute step duration or a sequence of consecutive step
    durations available while the refresh copies run.

    Returns a deterministic JSON-serializable plan with:

    - ``copy_ops``: every required cross-rank copy, annotated with its native source
      owner/slot, byte count, ceil microseconds, destination-stream timeline
      (``start_us``/``end_us``) and completing ``step`` (``None`` when exposed past the
      supplied steps);
    - ``rank_streams``: per-destination-rank serialized copy stream totals (ranks run in
      parallel, so the critical path is ``max_rank_stream_us``);
    - ``quiesce_patches``: Phase-0b ``(layer, rank, slots)`` tables that must clear only
      overwritten occupied target slots before copies start;
    - ``table_patches``: Phase-3 redirect tables for every changed ``(layer, rank)`` bank;
    - overlap accounting: ``copy_critical_path_us``, ``total_step_us``,
      ``overlapped_copy_us``, ``exposed_copy_tail_us``, ``publish_step`` (0-based step index
      whose end boundary publishes after the all-rank copy barrier, or ``None`` when the
      copy tail is exposed), ``publish_after_steps``, and ``publish_boundary_us``.

    Copies whose target slot previously held another expert require Phase-0b quiesce;
    filling a slot beyond the old budget does not.  Slots removed by a smaller target
    budget need no copy or quiesce and are cleared by their Phase-3 table patch.
    """
    expert_layout = expert_layout.strip().lower() if isinstance(expert_layout, str) else expert_layout
    if expert_layout not in EXPERT_LAYOUTS:
        raise ValueError(f"expert_layout must be one of {EXPERT_LAYOUTS}, got {expert_layout!r}")
    world_size = _require_int(world_size, "world_size", minimum=2)
    total_experts = _require_int(total_experts, "total_experts", minimum=2)
    if total_experts % world_size != 0:
        raise ValueError(
            f"total_experts ({total_experts}) must be divisible by world_size ({world_size})"
        )
    local_experts = total_experts // world_size
    per_expert_bytes = _require_int(per_expert_bytes, "per_expert_bytes", minimum=1)
    p2p_bandwidth_bps = _require_int(p2p_bandwidth_bps, "p2p_bandwidth_bps", minimum=1)
    steps = _normalize_step_durations(step_durations_us)

    source = _normalize_slot_layers(
        source_slots,
        "source_slots",
        world_size=world_size,
        total_experts=total_experts,
        expert_layout=expert_layout,
    )
    target = _normalize_slot_layers(
        target_slots,
        "target_slots",
        world_size=world_size,
        total_experts=total_experts,
        expert_layout=expert_layout,
    )
    if len(target) != len(source):
        raise ValueError(
            f"target_slots has {len(target)} layers but source_slots has {len(source)}"
        )

    transfer_us = estimated_transfer_us(per_expert_bytes, p2p_bandwidth_bps)
    rank_copy_ops: list[list[dict[str, object]]] = [[] for _ in range(world_size)]
    quiesce_patches: list[dict[str, object]] = []
    table_patches: list[dict[str, object]] = []

    for layer_idx in range(len(source)):
        for rank in range(world_size):
            src_slots = source[layer_idx][rank]
            dst_slots = target[layer_idx][rank]
            if src_slots == dst_slots:
                continue
            overwritten_slots: list[int] = []
            for slot_idx in range(max(len(src_slots), len(dst_slots))):
                old = src_slots[slot_idx] if slot_idx < len(src_slots) else None
                new = dst_slots[slot_idx] if slot_idx < len(dst_slots) else None
                if old == new:
                    continue
                if new is not None:
                    src_rank, native_slot = native_expert_position(
                        new,
                        world_size=world_size,
                        total_experts=total_experts,
                        expert_layout=expert_layout,
                    )
                    overwritten = old is not None
                    if overwritten:
                        overwritten_slots.append(slot_idx)
                    rank_copy_ops[rank].append(
                        {
                            "index": -1,
                            "layer": layer_idx,
                            "dst_rank": rank,
                            "dst_slot": slot_idx,
                            "global_expert": new,
                            "src_rank": src_rank,
                            "src_native_slot": native_slot,
                            "bytes": per_expert_bytes,
                            "estimated_transfer_us": transfer_us,
                            "requires_quiesce": overwritten,
                            "start_us": 0,
                            "end_us": 0,
                            "step": None,
                        }
                    )
                # A retired slot (new is None, old is not None) is cleared by the
                # Phase-3 redirect-table patch and needs no copy or Phase-0b quiesce.
            if overwritten_slots:
                quiesce_patches.append(
                    {"layer": layer_idx, "rank": rank, "slots": overwritten_slots}
                )
            redirect_table = [-1] * total_experts
            for slot_idx, global_expert in enumerate(dst_slots):
                if global_expert is not None:
                    redirect_table[global_expert] = local_experts + slot_idx
            table_patches.append(
                {
                    "layer": layer_idx,
                    "rank": rank,
                    "slots": list(dst_slots),
                    "redirect_table": redirect_table,
                }
            )

    cumulative_step_us: list[int] = []
    elapsed = 0
    for duration in steps:
        elapsed += duration
        cumulative_step_us.append(elapsed)

    def _completion_step(end_us: int) -> int | None:
        for step_idx, boundary_us in enumerate(cumulative_step_us):
            if end_us <= boundary_us:
                return step_idx
        return None

    rank_streams: list[dict[str, object]] = []
    copy_ops: list[dict[str, object]] = []
    for rank in range(world_size):
        ops = sorted(
            rank_copy_ops[rank],
            key=lambda op: (op["layer"], op["dst_slot"], op["global_expert"]),
        )
        cursor_us = 0
        rank_bytes = 0
        for op in ops:
            op["start_us"] = cursor_us
            cursor_us += op["estimated_transfer_us"]
            op["end_us"] = cursor_us
            op["step"] = _completion_step(cursor_us)
            rank_bytes += op["bytes"]
            op["index"] = len(copy_ops)
            copy_ops.append(op)
        rank_streams.append(
            {
                "rank": rank,
                "copy_count": len(ops),
                "bytes": rank_bytes,
                "estimated_us": cursor_us,
                "copy_indices": [op["index"] for op in ops],
            }
        )

    steps_summary: list[dict[str, object]] = []
    for step_idx, duration in enumerate(steps):
        step_copies = [op for op in copy_ops if op["step"] == step_idx]
        steps_summary.append(
            {
                "step": step_idx,
                "duration_us": duration,
                "cumulative_us": cumulative_step_us[step_idx],
                "copy_indices": [op["index"] for op in step_copies],
                "copy_count": len(step_copies),
                "bytes": sum(op["bytes"] for op in step_copies),
                "ranks": sorted({op["dst_rank"] for op in step_copies}),
            }
        )
    exposed_copy_indices = [op["index"] for op in copy_ops if op["step"] is None]

    copy_critical_path_us = max((stream["estimated_us"] for stream in rank_streams), default=0)
    total_step_us = cumulative_step_us[-1]
    publish_step: int | None = None
    if copy_ops:
        for step_idx, boundary_us in enumerate(cumulative_step_us):
            if copy_critical_path_us <= boundary_us:
                publish_step = step_idx
                break
    publish_after_steps = (
        0
        if not copy_ops
        else (publish_step + 1 if publish_step is not None else len(steps))
    )
    publish_boundary_us = (
        0
        if not copy_ops
        else (
            cumulative_step_us[publish_step]
            if publish_step is not None
            else copy_critical_path_us
        )
    )
    total_copy_bytes = sum(op["bytes"] for op in copy_ops)
    total_estimated_us = sum(op["estimated_transfer_us"] for op in copy_ops)

    return {
        "schema": "deepseek41.shadow-refresh-overlap.v1",
        "num_layers": len(source),
        "world_size": world_size,
        "total_experts": total_experts,
        "expert_layout": expert_layout,
        "per_expert_bytes": per_expert_bytes,
        "p2p_bandwidth_bps": p2p_bandwidth_bps,
        "step_durations_us": list(steps),
        "total_step_us": total_step_us,
        "copy_count": len(copy_ops),
        "total_copy_bytes": total_copy_bytes,
        "total_estimated_us": total_estimated_us,
        "copy_critical_path_us": copy_critical_path_us,
        "overlapped_copy_us": min(copy_critical_path_us, total_step_us),
        "exposed_copy_tail_us": max(0, copy_critical_path_us - total_step_us),
        "publish_step": publish_step,
        "publish_after_steps": publish_after_steps,
        "publish_boundary_us": publish_boundary_us,
        "requires_quiesce": bool(quiesce_patches),
        "quiesce_patches": quiesce_patches,
        "table_patches": table_patches,
        "copy_ops": copy_ops,
        "rank_streams": rank_streams,
        "steps": steps_summary,
        "exposed_copy_indices": exposed_copy_indices,
    }

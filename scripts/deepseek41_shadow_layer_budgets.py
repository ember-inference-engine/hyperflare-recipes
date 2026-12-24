#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Parse explicit per-layer DeepSeek V4.1 elastic shadow budgets for profile planners."""

from __future__ import annotations

import json
from pathlib import Path


LAYERS = 40


def parse_layer_budgets(
    spec: str,
    *,
    max_shadow_experts: int,
    num_layers: int = LAYERS,
) -> tuple[int, ...]:
    """Parse ``num_layers`` non-negative, non-all-zero shadow budgets.

    ``spec`` is a comma-separated integer list, an inline JSON list/object, or a path
    to a JSON file. File payloads are either a bare layer list/object or a profile
    object carrying ``shadow_experts``. Each budget is bounded by ``max_shadow_experts``.
    """
    text = spec.strip()
    if not text:
        raise ValueError("--ep-shadow-layer-budgets must not be empty")
    if text.startswith(("[", "{")):
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid --ep-shadow-layer-budgets JSON: {exc}") from exc
    elif "," in text:
        raw = []
        for part in text.split(","):
            item = part.strip()
            if not item:
                raise ValueError("--ep-shadow-layer-budgets contains an empty entry")
            try:
                raw.append(int(item, 10))
            except ValueError as exc:
                raise ValueError(
                    f"--ep-shadow-layer-budgets entry {item!r} is not an integer"
                ) from exc
    else:
        path = Path(text).expanduser()
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise ValueError(
                f"--ep-shadow-layer-budgets file cannot be read at {path}: {exc}"
            ) from exc
        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"invalid --ep-shadow-layer-budgets JSON at {path}: {exc}"
            ) from exc

    if isinstance(raw, dict) and "shadow_experts" in raw:
        raw = raw["shadow_experts"]

    if isinstance(raw, list):
        if len(raw) != num_layers:
            raise ValueError(
                f"--ep-shadow-layer-budgets layer list length ({len(raw)}) != num_layers ({num_layers})"
            )
        raw_layers = {idx: item for idx, item in enumerate(raw)}
    elif isinstance(raw, dict):
        raw_layers = {}
        for raw_key, item in raw.items():
            try:
                layer_idx = int(raw_key)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"--ep-shadow-layer-budgets contains non-integer layer key {raw_key!r}"
                ) from exc
            if layer_idx in raw_layers:
                raise ValueError(
                    f"--ep-shadow-layer-budgets contains duplicate layer key {layer_idx}"
                )
            raw_layers[layer_idx] = item
        expected = set(range(num_layers))
        if set(raw_layers) != expected:
            missing = sorted(expected - set(raw_layers))
            extra = sorted(set(raw_layers) - expected)
            raise ValueError(
                f"--ep-shadow-layer-budgets must cover layers 0..{num_layers - 1} exactly "
                f"(missing={missing[:8]}, extra={extra[:8]})"
            )
    else:
        raise ValueError(
            "--ep-shadow-layer-budgets must map layers via a list or JSON object"
        )

    budgets: list[int] = []
    for layer_idx in range(num_layers):
        value = raw_layers[layer_idx]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                f"--ep-shadow-layer-budgets layer {layer_idx} ({value!r}) "
                "must be a non-negative integer"
            )
        if value > max_shadow_experts:
            raise ValueError(
                f"--ep-shadow-layer-budgets layer {layer_idx} ({value}) "
                f"exceeds --ep-shadow-experts ({max_shadow_experts})"
            )
        budgets.append(value)
    if not any(budgets):
        raise ValueError("--ep-shadow-layer-budgets must enable at least one shadow slot")
    return tuple(budgets)

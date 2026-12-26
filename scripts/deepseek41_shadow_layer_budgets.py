#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Parse explicit per-layer DeepSeek V4.1 elastic shadow budgets for profile planners."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import stat


LAYERS = 40
MAX_INPUT_BYTES = 128 << 20
MAX_JSON_DEPTH = 128


def _identity(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )



def _unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON field {name}")
        result[name] = value
    return result


def _reject_constant(token):
    raise ValueError(f"non-finite JSON number {token}")


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {token}")
    return value


def _check_json_depth(text: str, source: str) -> None:
    depth = 0
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise ValueError(
                    f"invalid --ep-shadow-layer-budgets JSON at {source}: nested too deeply"
                )
        elif char in "]}":
            depth -= 1


def _load_json(text, source):
    _check_json_depth(text, source)
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_fields,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except RecursionError as exc:
        raise ValueError(
            f"invalid --ep-shadow-layer-budgets JSON at {source}: nested too deeply"
        ) from exc
    except ValueError as exc:
        raise ValueError(
            f"invalid --ep-shadow-layer-budgets JSON at {source}: {exc}"
        ) from exc


def _read_json_file(path: Path) -> str:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(
            f"--ep-shadow-layer-budgets file cannot be read at {path}: {exc}"
        ) from exc
    try:
        try:
            before = os.fstat(fd)
        except OSError as exc:
            raise ValueError(
                f"--ep-shadow-layer-budgets file cannot be read at {path}: {exc}"
            ) from exc
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(
                f"--ep-shadow-layer-budgets file must be a regular file at {path}"
            )
        if before.st_size > MAX_INPUT_BYTES:
            raise ValueError(
                f"--ep-shadow-layer-budgets file at {path} exceeds 128 MiB"
            )
        identity = _identity(before)
        try:
            with os.fdopen(fd, "rb", closefd=False) as stream:
                raw_bytes = stream.read(before.st_size + 1)
            after = os.fstat(fd)
        except OSError as exc:
            raise ValueError(
                f"--ep-shadow-layer-budgets file cannot be read at {path}: {exc}"
            ) from exc
    finally:
        os.close(fd)
    if len(raw_bytes) != before.st_size or _identity(after) != identity:
        raise ValueError(
            f"--ep-shadow-layer-budgets file changed while reading at {path}"
        )
    try:
        current = os.stat(path, follow_symlinks=False)
    except OSError as exc:
        raise ValueError(
            f"--ep-shadow-layer-budgets file changed while reading at {path}: {exc}"
        ) from exc
    if not stat.S_ISREG(current.st_mode) or _identity(current) != identity:
        raise ValueError(
            f"--ep-shadow-layer-budgets file changed while reading at {path}"
        )
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"invalid --ep-shadow-layer-budgets JSON at {path}: {exc}"
        ) from exc


def parse_layer_budgets(
    spec: str,
    *,
    max_shadow_experts: int,
    num_layers: int = LAYERS,
) -> tuple[int, ...]:
    """Parse ``num_layers`` non-negative, non-all-zero shadow budgets.

    ``spec`` is a comma-separated integer list, an inline JSON list/object, or a path
    to a regular JSON file. File payloads are either a bare layer list/object or a profile
    object carrying ``shadow_experts``. Each budget is bounded by ``max_shadow_experts``.
    """
    text = spec.strip()
    if not text:
        raise ValueError("--ep-shadow-layer-budgets must not be empty")
    if len(text) > MAX_INPUT_BYTES:
        raise ValueError("--ep-shadow-layer-budgets specification exceeds 128 MiB")
    if text.startswith(("[", "{")):
        raw = _load_json(text, "inline")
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
        raw = _load_json(_read_json_file(path), str(path))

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

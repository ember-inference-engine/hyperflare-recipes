# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Canonical Transformers structure for prepared model components."""

import json
import math
import os
from pathlib import Path
import stat

import torch

MAX_CHECKPOINT_CONFIG_BYTES = 128 << 20


def canonical_tree(model_type, config):
    """Construct geometry and component methods without allocating model weights.

    Recipes replace execution and attach checkpoint tensors before capture.
    The canonical attention setting supplies module construction semantics;
    serving executes only the recipe's captured graphs.
    """
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = model_type(config)
    return model.eval().requires_grad_(False)


def _identity(info) -> tuple[int, int, int, int, int]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _entry(info) -> tuple[int, int, int, int, int, int]:
    return (stat.S_IFMT(info.st_mode), *_identity(info))


def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON number: {token}")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {token}")
    return value


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON key: {name}")
        result[name] = value
    return result


def _read_checkpoint_config(metadata_path) -> dict:
    """Read one checkpoint config.json from a bounded regular-file snapshot.

    Symlinks are rejected fail-closed: with pure path syscalls a followed
    symlink target and its entry cannot both be the final observation, so a
    stable symlink target/entry swap is indistinguishable from a clean read.
    """
    path = Path(metadata_path) / "config.json"
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        entry_before = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{path}: checkpoint config cannot be inspected: {exc}") from exc
    if not stat.S_ISREG(entry_before.st_mode):
        raise ValueError(f"{path}: checkpoint config must be a regular non-symlink file")
    if entry_before.st_size > MAX_CHECKPOINT_CONFIG_BYTES:
        raise ValueError(f"{path}: checkpoint config exceeds 128 MiB")
    entry_identity = _identity(entry_before)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"{path}: checkpoint config cannot be read: {exc}") from exc
    try:
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                raise ValueError(f"{path}: checkpoint config must be a regular file")
            if before.st_size > MAX_CHECKPOINT_CONFIG_BYTES:
                raise ValueError(f"{path}: checkpoint config exceeds 128 MiB")
            before_identity = _identity(before)
            if before_identity != entry_identity:
                raise ValueError(f"{path}: checkpoint config changed while opening")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                raw = stream.read(before.st_size + 1)
            after = os.fstat(fd)
        except OSError as exc:
            raise ValueError(f"{path}: checkpoint config cannot be read: {exc}") from exc
    finally:
        os.close(fd)
    if len(raw) != before.st_size or _identity(after) != before_identity:
        raise ValueError(f"{path}: checkpoint config changed while reading")
    try:
        # Keep the final lstat as the last path observation so a
        # regular-to-symlink same-inode swap between the post-read stat and
        # lstat is rejected.
        target_after = os.stat(path)
        entry_after = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{path}: checkpoint config changed while reading: {exc}") from exc
    if (
        not stat.S_ISREG(target_after.st_mode)
        or _identity(target_after) != before_identity
        or not stat.S_ISREG(entry_after.st_mode)
        or _entry(entry_after) != _entry(entry_before)
    ):
        raise ValueError(f"{path}: checkpoint config changed while reading")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: checkpoint config is not valid UTF-8: {exc}") from exc
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except RecursionError as exc:
        raise ValueError(f"{path}: checkpoint config JSON nested too deeply") from exc
    except ValueError as exc:
        raise ValueError(f"{path}: invalid checkpoint config JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: checkpoint config must be a JSON object")
    return payload


def validate_max_position_embeddings(metadata_path, context: int, *, recipe: str) -> int | None:
    """Reject a requested context exceeding the checkpoint's declared max_position_embeddings."""
    raw = _read_checkpoint_config(metadata_path)
    text = raw.get("text_config", raw) if isinstance(raw.get("text_config"), dict) else raw
    limit = text.get("max_position_embeddings", raw.get("max_position_embeddings"))
    if limit is None:
        return None
    if type(limit) is not int or limit <= 0:
        raise ValueError(f"{recipe}: invalid checkpoint max_position_embeddings {limit!r}")
    if context > limit:
        raise ValueError(
            f"{recipe} context {context} exceeds checkpoint max_position_embeddings {limit}"
        )
    return limit

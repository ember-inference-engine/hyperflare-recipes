# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compact-CSF shadow scale accounting and manifest capacity computation for DeepSeek V4.1 DP-EP.

Checkpoint metadata JSON (safetensors headers, container ``manifest.json`` and flat
``model.safetensors.index.json``) is parsed strictly: duplicate keys, non-finite
numbers, nested-recursion, oversized or changing metadata files, negative or malformed
``data_offsets``, unaligned exception byte counts, duplicate shard entries, duplicate CSF
tensor keys across shards, and empty/non-list/absent container ``shards`` fail closed
(raising ``ValueError`` in the strict inspector and returning ``None`` from
``inspect_checkpoint_csf_shadow_metadata``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
import stat
import struct

from hyperflare_recipes.components.shadow_csf import (
    CompactCsfSubArenaLayout,
    align_csf_record_capacity,
    compact_csf_exception_record_count,
)
from .config import MAX_EP_SHADOW_EXPERTS, QUALIFIED_ENCODER_SCHEDULE, TEXT_GEOMETRY, _align_up

_CSF_EXCEPTION_RECORD_WIDTHS: dict[str, tuple[int, str]] = {
    ".mxfp4_csf_exceptions": (4, "mxfp4"),
    ".csf32_exceptions": (2, "nvfp4"),
}
_CSF_EXCEPTION_SUFFIXES = tuple(_CSF_EXCEPTION_RECORD_WIDTHS)
_MAX_SAFETENSORS_HEADER_BYTES = 256 << 20
MAX_METADATA_JSON_BYTES = 128 << 20
_MAX_METADATA_JSON_BYTES = MAX_METADATA_JSON_BYTES

_KV_PAGE_TOKENS = 128
_KV_COMPRESSED_RECORD_BYTES = 288
_KV_INDEX_RECORD_BYTES = 68
_KV_INTERLEAVED_PLANE_ALIGNMENT = 256


def kv_page_bytes(
    text=TEXT_GEOMETRY,
    *,
    schedule=QUALIFIED_ENCODER_SCHEDULE,
    interleaved_kv_pages: bool = False,
    page_tokens: int = _KV_PAGE_TOKENS,
) -> int:
    """Return the exact DeepSeek V4.1 compressed KV bytes represented by one logical page.

    The calculation matches ``pool.page_bytes`` for a ``ModelConfig`` built from ``text`` and
    ``schedule`` without importing PyTorch, so offline shadow-budget tools and CPU tests can
    convert reclaimed device bytes into KV pool pages. ``interleaved_kv_pages=True`` applies the
    same 256-byte plane and slab alignment as ``pool.interleaved_page_layout``.
    """
    if type(page_tokens) is not int or page_tokens <= 0:
        raise ValueError(f"page_tokens must be a positive integer, got {page_tokens!r}")
    if type(interleaved_kv_pages) is not bool:
        raise TypeError(f"interleaved_kv_pages must be a boolean, got {interleaved_kv_pages!r}")
    if not isinstance(text, Mapping) or not isinstance(schedule, Mapping):
        raise ValueError("text and schedule must be mappings")
    layers = int(text["num_hidden_layers"])
    ratios = schedule.get("compress_ratios")
    source_layers = schedule.get("kv_source_layer_ids")
    if not isinstance(ratios, (list, tuple)) or len(ratios) != layers:
        raise ValueError(
            f"compress_ratios must cover all {layers} layers, got "
            f"{None if ratios is None else len(ratios)} entries"
        )
    if not isinstance(source_layers, (list, tuple)) or not source_layers:
        raise ValueError("schedule must declare at least one kv_source_layer_ids entry")
    planes: list[int] = []
    for layer in source_layers:
        if type(layer) is not int or not 0 <= layer < layers:
            raise ValueError(f"kv source layer ID {layer!r} is out of range [0, {layers})")
        ratio = ratios[layer]
        if type(ratio) is not int or ratio not in (1, 2):
            raise ValueError(f"kv source layer {layer} has unsupported compression ratio {ratio!r}")
        if page_tokens % ratio:
            raise ValueError(
                f"page_tokens ({page_tokens}) must be divisible by layer {layer} ratio ({ratio})"
            )
        records = page_tokens // ratio
        planes.extend(
            (records * _KV_COMPRESSED_RECORD_BYTES, records * _KV_INDEX_RECORD_BYTES)
        )
    if not interleaved_kv_pages:
        return sum(planes)
    offset = 0
    for nbytes in planes:
        offset = _align_up(offset, _KV_INTERLEAVED_PLANE_ALIGNMENT) + nbytes
    return _align_up(offset, _KV_INTERLEAVED_PLANE_ALIGNMENT)


def dp_ep_shadow_kv_pages(
    shadow_bytes: int,
    *,
    page_bytes: int | None = None,
    text=TEXT_GEOMETRY,
    schedule=QUALIFIED_ENCODER_SCHEDULE,
    interleaved_kv_pages: bool = False,
) -> int:
    """Return whole KV pool pages freed per rank by reclaiming ``shadow_bytes`` device bytes."""
    if isinstance(shadow_bytes, bool) or not isinstance(shadow_bytes, int) or shadow_bytes < 0:
        raise ValueError(f"shadow_bytes must be a non-negative integer, got {shadow_bytes!r}")
    if page_bytes is None:
        page_bytes = kv_page_bytes(
            text, schedule=schedule, interleaved_kv_pages=interleaved_kv_pages
        )
    if isinstance(page_bytes, bool) or not isinstance(page_bytes, int) or page_bytes <= 0:
        raise ValueError(f"page_bytes must be a positive integer, got {page_bytes!r}")
    return shadow_bytes // page_bytes


def _shadow_layer_budgets(
    *,
    num_shadow_experts: int,
    layer_shadow_experts: Sequence[int] | None,
    num_layers: int,
) -> tuple[int, ...]:
    if (
        isinstance(num_shadow_experts, bool)
        or not isinstance(num_shadow_experts, int)
        or not 0 <= num_shadow_experts <= MAX_EP_SHADOW_EXPERTS
    ):
        raise ValueError(
            f"num_shadow_experts must be an integer in [0, {MAX_EP_SHADOW_EXPERTS}], "
            f"got {num_shadow_experts!r}"
        )
    if layer_shadow_experts is None:
        return (num_shadow_experts,) * num_layers
    if isinstance(layer_shadow_experts, (str, bytes)):
        raise ValueError("layer_shadow_experts must be a sequence of non-negative integers")
    budgets = tuple(layer_shadow_experts)
    if len(budgets) != num_layers:
        raise ValueError(
            f"layer_shadow_experts length ({len(budgets)}) != num_layers ({num_layers})"
        )
    for layer, budget in enumerate(budgets):
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            raise ValueError(
                f"layer_shadow_experts[{layer}] must be a non-negative integer, got {budget!r}"
            )
        if budget > num_shadow_experts:
            raise ValueError(
                f"layer_shadow_experts[{layer}] ({budget}) exceeds num_shadow_experts ({num_shadow_experts})"
            )
    return budgets


def _shadow_csf_exception_count(tensors: Mapping[str, object], base: str) -> tuple[str, int]:
    found: list[tuple[str, int]] = []
    for suffix in (".mxfp4_csf_exceptions", ".csf32_exceptions"):
        metadata = tensors.get(base + suffix)
        if metadata is None:
            continue
        found.append((suffix.lstrip("."), compact_csf_exception_record_count(metadata, suffix=suffix)))
    if not found:
        raise ValueError(
            f"missing compact CSF exception tensors for {base}; expected "
            f"{base}.mxfp4_csf_exceptions or {base}.csf32_exceptions"
        )
    if len(found) > 1:
        raise ValueError(
            f"ambiguous compact CSF exception encodings for {base}: {[item[0] for item in found]}"
        )
    return found[0]


def dp_ep_shadow_csf_layer_capacities(
    *,
    checkpoint_tensors: Mapping[str, object],
    num_shadow_experts: int,
    layer_shadow_experts: Sequence[int] | None = None,
    text=TEXT_GEOMETRY,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Compute signed per-layer aligned CSF record capacities ``(w13_caps, w2_caps)``.

    For each main decoder layer ``l`` with ``K_l > 0``:
    - ``w13_caps[l] = max(16, align16(max(max(w3_exc), max(w1_exc))))`` across all global experts
      (matching two-section ``sections=2`` gate/up storage for ``Mxfp4CsfWeights``).
    - ``w2_caps[l]  = max(16, align16(max(w2_exc)))`` across all global experts (``sections=1``).
    Layers with ``K_l == 0`` report ``0`` (unpadded native-only CSF scales).
    """
    if not isinstance(checkpoint_tensors, Mapping):
        raise ValueError("checkpoint_tensors must be a tensor metadata mapping")
    num_layers = int(text["num_hidden_layers"])
    total_experts = int(text["n_routed_experts"])
    budgets = _shadow_layer_budgets(
        num_shadow_experts=num_shadow_experts,
        layer_shadow_experts=layer_shadow_experts,
        num_layers=num_layers,
    )
    w13_caps: list[int] = []
    w2_caps: list[int] = []
    for layer, budget in enumerate(budgets):
        if budget == 0:
            w13_caps.append(0)
            w2_caps.append(0)
            continue
        counts: dict[str, list[int]] = {}
        encodings: set[str] = set()
        for projection in ("w3", "w1", "w2"):
            projection_counts: list[int] = []
            for expert in range(total_experts):
                base = f"layers.{layer}.ffn.experts.{expert}.{projection}.scale"
                encoding, count = _shadow_csf_exception_count(checkpoint_tensors, base)
                encodings.add(encoding)
                projection_counts.append(count)
            counts[projection] = projection_counts
        if len(encodings) != 1:
            raise ValueError(
                f"checkpoint mixes compact CSF scale encodings on layer {layer}: {sorted(encodings)}"
            )
        w13_caps.append(align_csf_record_capacity(max(max(counts["w3"]), max(counts["w1"]))))
        w2_caps.append(align_csf_record_capacity(max(counts["w2"])))
    return tuple(w13_caps), tuple(w2_caps)


def dp_ep_shadow_native_scale_bytes(
    world_size: int,
    *,
    num_shadow_experts: int,
    layer_shadow_experts: Sequence[int] | None = None,
    text=TEXT_GEOMETRY,
) -> int:
    """Return the native E8M0 block-scale bytes counted for shadow slots only."""
    num_layers = int(text["num_hidden_layers"])
    budgets = _shadow_layer_budgets(
        num_shadow_experts=num_shadow_experts,
        layer_shadow_experts=layer_shadow_experts,
        num_layers=num_layers,
    )
    if world_size < 2 or not any(budgets):
        return 0
    hidden = int(text["hidden_size"])
    inter = int(text["moe_intermediate_size"])
    w13_scale = _align_up(2 * inter, 128) * _align_up(hidden // 32, 4)
    w2_scale = _align_up(hidden, 128) * _align_up(inter // 32, 4)
    per_expert_scale = w13_scale + w2_scale
    return sum(budget * per_expert_scale for budget in budgets if budget > 0)


def mask_ep_shadow_csf_capacities(
    *,
    w13_caps: Sequence[int],
    w2_caps: Sequence[int],
    num_shadow_experts: int,
    layer_shadow_experts: Sequence[int] | None = None,
    text=TEXT_GEOMETRY,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Mask full or precomputed per-layer CSF record capacities by active shadow layer budgets."""
    num_layers = int(text["num_hidden_layers"])
    budgets = _shadow_layer_budgets(
        num_shadow_experts=num_shadow_experts,
        layer_shadow_experts=layer_shadow_experts,
        num_layers=num_layers,
    )
    if len(w13_caps) != num_layers or len(w2_caps) != num_layers:
        raise ValueError(
            f"CSF record capacity length mismatch: expected {num_layers}, "
            f"got w13={len(w13_caps)} w2={len(w2_caps)}"
        )
    masked_w13: list[int] = []
    masked_w2: list[int] = []
    for layer, budget in enumerate(budgets):
        if budget == 0:
            masked_w13.append(0)
            masked_w2.append(0)
            continue
        cap_w13 = w13_caps[layer]
        cap_w2 = w2_caps[layer]
        for label, cap in (("w13", cap_w13), ("w2", cap_w2)):
            if isinstance(cap, bool) or not isinstance(cap, int) or cap < 16 or cap % 16 != 0:
                raise ValueError(
                    f"ep_shadow_csf_{label}_record_capacity[{layer}] ({cap!r}) must be >= 16 and divisible by 16"
                )
        masked_w13.append(cap_w13)
        masked_w2.append(cap_w2)
    return tuple(masked_w13), tuple(masked_w2)


def _unique_metadata_object(pairs: Sequence[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_metadata_constant(value: str):
    raise ValueError(f"non-finite JSON constant {value}")


def _finite_metadata_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite JSON number {value}")
    return parsed


def parse_metadata_json_strict(raw: bytes | str) -> object:
    """Strictly parse checkpoint metadata JSON, rejecting duplicate keys and non-finite numbers."""
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8 in checkpoint metadata JSON: {exc}") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_metadata_object,
            parse_constant=_reject_metadata_constant,
            parse_float=_finite_metadata_float,
        )
    except RecursionError as exc:
        raise ValueError("checkpoint metadata JSON nested too deeply") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed checkpoint metadata JSON: {exc}") from exc


def _file_identity(info: os.stat_result) -> tuple[int | None, int, int, int, int | None]:
    return (
        getattr(info, "st_dev", None),
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        getattr(info, "st_ctime_ns", None),
    )


def _read_fd_exact(fd: int, size: int, *, truncated: str) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = os.read(fd, min(remaining, 1 << 20))
        if not chunk:
            raise ValueError(truncated)
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _verify_path_identity(
    path: Path,
    identity: tuple[int, int, int, int, int],
    message: str,
    *,
    is_symlink: bool = False,
    entry_identity: tuple[int, int, int, int, int] | None = None,
) -> None:
    try:
        target_after = os.stat(path)
        entry_after = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{message}: {exc}") from exc
    if not stat.S_ISREG(target_after.st_mode) or _file_identity(target_after) != identity:
        raise ValueError(message)
    if is_symlink:
        if (
            not stat.S_ISLNK(entry_after.st_mode)
            or entry_identity is None
            or _file_identity(entry_after) != entry_identity
        ):
            raise ValueError(message)
        try:
            target_final = os.stat(path)
        except OSError as exc:
            raise ValueError(f"{message}: {exc}") from exc
        if not stat.S_ISREG(target_final.st_mode) or _file_identity(target_final) != identity:
            raise ValueError(message)
    elif not stat.S_ISREG(entry_after.st_mode) or _file_identity(entry_after) != identity:
        raise ValueError(message)


def read_metadata_mapping_strict(path: Path) -> Mapping[str, object]:
    """Read and strictly parse a JSON object file, raising ``ValueError`` on any error."""
    base_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        entry_before = os.lstat(path)
        is_symlink = stat.S_ISLNK(entry_before.st_mode)
        if is_symlink:
            target_before = os.stat(path)
            if not stat.S_ISREG(target_before.st_mode):
                raise ValueError("metadata JSON path must be a regular file")
            expected_before = _file_identity(target_before)
            flags = base_flags
        elif stat.S_ISREG(entry_before.st_mode):
            expected_before = _file_identity(entry_before)
            flags = base_flags | getattr(os, "O_NOFOLLOW", 0)
        else:
            raise ValueError("metadata JSON path must be a regular file")
        entry_identity = _file_identity(entry_before)
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"failed to read {path.name}: {exc}") from exc
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("metadata JSON path must be a regular file")
        if before.st_size > min(MAX_METADATA_JSON_BYTES, _MAX_METADATA_JSON_BYTES):
            raise ValueError("metadata JSON exceeds 128 MiB")
        identity = _file_identity(before)
        raw = _read_fd_exact(
            fd,
            before.st_size,
            truncated="metadata JSON truncated while reading",
        )
        after = os.fstat(fd)
    except OSError as exc:
        raise ValueError(f"failed to read {path.name}: {exc}") from exc
    finally:
        os.close(fd)
    if _file_identity(after) != identity or identity != expected_before:
        raise ValueError("metadata JSON changed while reading")
    _verify_path_identity(
        path,
        identity,
        f"metadata JSON changed while reading: {path.name}",
        is_symlink=is_symlink,
        entry_identity=entry_identity,
    )
    try:
        parsed = parse_metadata_json_strict(raw)
    except ValueError as exc:
        raise ValueError(f"invalid JSON in {path.name}: {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError(f"{path.name} must contain a JSON object")
    return parsed


def read_safetensors_header_strict(path: Path) -> Mapping[str, object]:
    """Read and strictly validate the JSON header of a single safetensors shard."""
    base_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        entry_before = os.lstat(path)
        is_symlink = stat.S_ISLNK(entry_before.st_mode)
        if is_symlink:
            target_before = os.stat(path)
            if not stat.S_ISREG(target_before.st_mode):
                raise ValueError(f"checkpoint safetensors shard is not a regular file: {path.name}")
            expected_before = _file_identity(target_before)
            flags = base_flags
        elif stat.S_ISREG(entry_before.st_mode):
            expected_before = _file_identity(entry_before)
            flags = base_flags | getattr(os, "O_NOFOLLOW", 0)
        else:
            raise ValueError(f"checkpoint safetensors shard is not a regular file: {path.name}")
        entry_identity = _file_identity(entry_before)
        fd = os.open(path, flags)
    except (FileNotFoundError, NotADirectoryError):
        raise ValueError(f"checkpoint safetensors shard is missing: {path.name}") from None
    except OSError as exc:
        raise ValueError(f"failed to read checkpoint shard {path.name}: {exc}") from exc
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"checkpoint safetensors shard is not a regular file: {path.name}")
        identity = _file_identity(before)
        prefix = _read_fd_exact(
            fd,
            8,
            truncated=f"truncated safetensors header length in {path.name}",
        )
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"invalid safetensors header length {header_len} in {path.name}")
        raw = _read_fd_exact(
            fd,
            header_len,
            truncated=f"truncated safetensors header payload in {path.name}",
        )
        after = os.fstat(fd)
    except OSError as exc:
        raise ValueError(f"failed to read checkpoint shard {path.name}: {exc}") from exc
    finally:
        os.close(fd)
    if _file_identity(after) != identity or identity != expected_before:
        raise ValueError(f"checkpoint safetensors shard changed while reading: {path.name}")
    _verify_path_identity(
        path,
        identity,
        f"checkpoint safetensors shard changed while reading: {path.name}",
        is_symlink=is_symlink,
        entry_identity=entry_identity,
    )
    try:
        parsed = parse_metadata_json_strict(raw)
    except ValueError as exc:
        raise ValueError(f"malformed safetensors JSON header in {path.name}: {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError(f"safetensors header in {path.name} must be a JSON object")
    return parsed


def _parse_metadata_json(raw: bytes | str) -> object | None:
    try:
        return parse_metadata_json_strict(raw)
    except ValueError:
        return None


def _read_metadata_mapping(path: Path) -> Mapping[str, object] | None:
    try:
        return read_metadata_mapping_strict(path)
    except ValueError:
        return None


def _read_safetensors_header(path: Path) -> Mapping[str, object] | None:
    try:
        return read_safetensors_header_strict(path)
    except ValueError:
        return None


def _entry_present(path: Path) -> bool:
    """Return whether a path entry exists without following symlinks."""
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        raise ValueError(f"cannot inspect checkpoint path {path}: {exc}") from exc
    return True


def inspect_checkpoint_csf_shadow_metadata_strict(
    checkpoint_path: str | Path,
    *,
    num_shadow_experts: int = 1,
    layer_shadow_experts: Sequence[int] | None = None,
    text=TEXT_GEOMETRY,
) -> tuple[tuple[int, ...], tuple[int, ...], str] | None:
    """Strictly inspect container, indexed, or flat safetensors headers for CSF shadow capacities.

    Shared strict reader used by both ``inspect_checkpoint_csf_shadow_metadata`` (which converts
    ``ValueError`` to ``None`` for capacity-inference callers) and ``export_audit`` (which fails
    closed on ``ValueError`` during pre-pack validation).

    Returns ``None`` on genuinely absent checkpoint paths or genuinely native-scale checkpoints
    (zero CSF exception tensors referenced or present, and no CSF container schema). Raises
    ``ValueError`` on a present non-directory checkpoint path, present non-regular or dangling
    ``manifest.json``/``model.safetensors.index.json``/``model.safetensors`` entries, incomplete
    container layouts, malformed/duplicate/non-finite metadata JSON, empty/non-list/absent or
    duplicate container ``shards``, missing shards, negative or inverted ``data_offsets``, byte
    lengths not divisible by the encoding record width (4 for mxfp4, 2 for csf32), duplicate CSF
    tensor keys across shards, mixed encodings, or incomplete CSF exception tensor coverage.
    """
    path = Path(checkpoint_path).expanduser()
    if not _entry_present(path):
        return None
    if not path.is_dir():
        raise ValueError(f"checkpoint path must be a directory: {path}")

    shard_paths: list[Path]
    csf_indexed = False
    csf_declared = False
    container_root: Path | None = None
    for candidate in (path.parent, path):
        manifest = candidate / "manifest.json"
        tensors = candidate / "tensors"
        if _entry_present(manifest) or _entry_present(tensors):
            if not manifest.is_file():
                raise ValueError(f"checkpoint container manifest must be a regular file: {manifest}")
            if not tensors.is_dir():
                raise ValueError(f"checkpoint container tensors must be a directory: {tensors}")
            container_root = candidate
            break

    if container_root is not None:
        tensors_dir = container_root / "tensors"
        manifest_raw = read_metadata_mapping_strict(container_root / "manifest.json")
        schema = manifest_raw.get("schema")
        if isinstance(schema, str) and "csf" in schema.lower():
            csf_declared = True
        shards = manifest_raw.get("shards")
        if not isinstance(shards, list) or not shards:
            raise ValueError(
                "container manifest.json must declare a non-empty shards list"
            )
        candidate_paths: list[Path] = []
        seen_shards: set[str] = set()
        for entry in shards:
            name = entry.get("file") if isinstance(entry, Mapping) else None
            if not isinstance(name, str) or not name or Path(name).name != name:
                raise ValueError(f"invalid shard filename in container manifest.json: {name!r}")
            if name in seen_shards:
                raise ValueError(f"duplicate shard filename in container manifest.json: {name!r}")
            seen_shards.add(name)
            candidate_paths.append(tensors_dir / name)
        shard_paths = candidate_paths
    else:
        index_path = path / "model.safetensors.index.json"
        if _entry_present(index_path):
            if not index_path.is_file():
                raise ValueError(f"checkpoint shard index must be a regular file: {index_path}")
            index_raw = read_metadata_mapping_strict(index_path)
            weight_map = index_raw.get("weight_map")
            if not isinstance(weight_map, Mapping):
                raise ValueError("model.safetensors.index.json missing weight_map object")
            relevant_files: set[str] = set()
            for key, fname in weight_map.items():
                if isinstance(key, str) and key.startswith("layers.") and key.endswith(_CSF_EXCEPTION_SUFFIXES):
                    csf_indexed = True
                    if not isinstance(fname, str) or not fname or Path(fname).name != fname:
                        raise ValueError(
                            f"invalid shard filename {fname!r} for CSF key {key!r} in weight_map"
                        )
                    relevant_files.add(fname)
            if not csf_indexed:
                # Fast exit on native-scale checkpoints without opening any shard files.
                return None
            shard_paths = [path / fname for fname in sorted(relevant_files)]
        else:
            single = path / "model.safetensors"
            if _entry_present(single):
                if not single.is_file():
                    raise ValueError(f"checkpoint shard must be a regular file: {single}")
                shard_paths = [single]
            else:
                shard_paths = sorted(path.glob("*.safetensors"))

    if not shard_paths:
        if csf_indexed or csf_declared:
            raise ValueError("checkpoint declared CSF exception metadata but no shard files were found")
        return None

    missing = [shard.name for shard in shard_paths if not shard.is_file()]
    if missing:
        raise ValueError(
            "checkpoint missing referenced safetensors shard(s): " + ", ".join(missing[:6])
        )

    tensors: dict[str, dict[str, object]] = {}
    observed_encodings: set[str] = set()
    saw_any_csf_suffix = False
    for shard in shard_paths:
        header = read_safetensors_header_strict(shard)
        for key, entry in header.items():
            if not isinstance(key, str):
                continue
            matched_suffix = next(
                (suffix for suffix in _CSF_EXCEPTION_SUFFIXES if key.endswith(suffix)),
                None,
            )
            if matched_suffix is None:
                continue
            saw_any_csf_suffix = True
            if not key.startswith("layers."):
                continue
            if not isinstance(entry, Mapping):
                raise ValueError(
                    f"checkpoint CSF tensor entry {key!r} in {shard.name} is not an object"
                )
            offsets = entry.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or type(offsets[0]) is not int
                or type(offsets[1]) is not int
                or offsets[0] < 0
                or offsets[1] < offsets[0]
            ):
                raise ValueError(
                    f"checkpoint CSF tensor {key!r} in {shard.name} has invalid data_offsets {offsets!r}"
                )
            nbytes = offsets[1] - offsets[0]
            record_width, quant_name = _CSF_EXCEPTION_RECORD_WIDTHS[matched_suffix]
            if nbytes % record_width != 0:
                raise ValueError(
                    f"checkpoint CSF tensor {key!r} byte length ({nbytes}) is not divisible by "
                    f"{quant_name} record width ({record_width})"
                )
            if key in tensors:
                raise ValueError(
                    f"duplicate checkpoint CSF tensor {key!r} across shards (repeated in {shard.name})"
                )
            observed_encodings.add(quant_name)
            shape = entry.get("shape")
            tensors[key] = {
                "shape": tuple(shape) if isinstance(shape, list) else (),
                "nbytes": nbytes,
            }

    if not tensors:
        if csf_indexed or csf_declared or saw_any_csf_suffix:
            raise ValueError(
                "checkpoint declared CSF exception tensors but shard headers lacked complete layers.* CSF entries"
            )
        return None
    if len(observed_encodings) != 1:
        raise ValueError(
            f"checkpoint mixes compact CSF scale encodings across tensors: {sorted(observed_encodings)}"
        )
    total_experts = int(text["n_routed_experts"])
    if total_experts <= 0:
        raise ValueError(f"n_routed_experts must be positive, got {total_experts!r}")

    w13_caps, w2_caps = dp_ep_shadow_csf_layer_capacities(
        checkpoint_tensors=tensors,
        num_shadow_experts=num_shadow_experts,
        layer_shadow_experts=layer_shadow_experts,
        text=text,
    )
    masked_w13, masked_w2 = mask_ep_shadow_csf_capacities(
        w13_caps=w13_caps,
        w2_caps=w2_caps,
        num_shadow_experts=num_shadow_experts,
        layer_shadow_experts=layer_shadow_experts,
        text=text,
    )
    return masked_w13, masked_w2, next(iter(observed_encodings))


def inspect_checkpoint_csf_shadow_metadata(
    checkpoint_path: str | Path,
    *,
    text=TEXT_GEOMETRY,
) -> tuple[tuple[int, ...], tuple[int, ...], str] | None:
    """Inspect local safetensors headers for complete DeepSeek V4.1 CSF shadow capacities.

    Reads only the JSON safetensors headers (no tensor payload reads) via the shared strict
    reader ``inspect_checkpoint_csf_shadow_metadata_strict``, supporting both
    ``lil-mxfp4-csf-checkpoint/1`` containers (``root/manifest.json`` + ``root/tensors/``)
    and flat safetensors directories (``model.safetensors.index.json`` or ``model.safetensors``).
    Returns ``(w13_caps, w2_caps, quantization)`` across all backbone layers when complete,
    well-formed pre-compressed CSF exception tensors exist on disk, or ``None`` otherwise.
    """
    try:
        return inspect_checkpoint_csf_shadow_metadata_strict(
            checkpoint_path,
            num_shadow_experts=1,
            layer_shadow_experts=None,
            text=text,
        )
    except ValueError:
        return None


def dp_ep_shadow_csf_scale_bytes_from_capacities(
    world_size: int,
    *,
    w13_caps: Sequence[int],
    w2_caps: Sequence[int],
    quantization: str = "mxfp4",
    num_shadow_experts: int,
    layer_shadow_experts: Sequence[int] | None = None,
    text=TEXT_GEOMETRY,
) -> int:
    """Return padded compact-CSF sub-arena bytes added by DP-EP shadow slots from per-layer capacities.

    Under DP-EP each rank holds full unsharded expert intermediate rows
    (``moe_intermediate_size = 2304`` for DeepSeek V4.1, NOT ``inter // world_size``):
    - W13: ``rows = inter``, ``columns = hidden // 32`` (MXFP4) or ``hidden // 16`` (NVFP4),
      ``sections = 2``, ``storage_experts = 2 * (local_experts + K_l)``.
    - W2:  ``rows = hidden``, ``columns = inter // 32`` (MXFP4) or ``inter // 16`` (NVFP4),
      ``sections = 1``, ``storage_experts = local_experts + K_l``.
    """
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 2:
        raise ValueError(f"world_size must be an integer >= 2, got {world_size!r}")
    if quantization not in ("mxfp4", "nvfp4"):
        raise ValueError(f"unsupported compact CSF quantization {quantization!r}")
    num_layers = int(text["num_hidden_layers"])
    budgets = _shadow_layer_budgets(
        num_shadow_experts=num_shadow_experts,
        layer_shadow_experts=layer_shadow_experts,
        num_layers=num_layers,
    )
    if not any(budgets):
        return 0
    hidden = int(text["hidden_size"])
    inter = int(text["moe_intermediate_size"])
    total_experts = int(text["n_routed_experts"])
    if total_experts % world_size:
        raise ValueError(
            f"total_experts ({total_experts}) must be divisible by world_size ({world_size})"
        )
    if hidden % 32 or inter % 32:
        raise ValueError("compact CSF shadow geometry must align hidden and intermediate to 32")
    local_experts = total_experts // world_size
    masked_w13, masked_w2 = mask_ep_shadow_csf_capacities(
        w13_caps=w13_caps,
        w2_caps=w2_caps,
        num_shadow_experts=num_shadow_experts,
        layer_shadow_experts=budgets,
        text=text,
    )
    block_size = 32 if quantization == "mxfp4" else 16
    w13_cols = hidden // block_size
    w2_cols = inter // block_size
    total = 0
    for layer, budget in enumerate(budgets):
        if budget == 0:
            continue
        w13_with = CompactCsfSubArenaLayout(
            rows=inter,
            columns=w13_cols,
            quantization=quantization,
            storage_experts=2 * (local_experts + budget),
            sections=2,
            record_capacity=masked_w13[layer],
        ).total_bytes
        w13_base = CompactCsfSubArenaLayout(
            rows=inter,
            columns=w13_cols,
            quantization=quantization,
            storage_experts=2 * local_experts,
            sections=2,
            record_capacity=masked_w13[layer],
        ).total_bytes
        w2_with = CompactCsfSubArenaLayout(
            rows=hidden,
            columns=w2_cols,
            quantization=quantization,
            storage_experts=local_experts + budget,
            sections=1,
            record_capacity=masked_w2[layer],
        ).total_bytes
        w2_base = CompactCsfSubArenaLayout(
            rows=hidden,
            columns=w2_cols,
            quantization=quantization,
            storage_experts=local_experts,
            sections=1,
            record_capacity=masked_w2[layer],
        ).total_bytes
        total += (w13_with - w13_base) + (w2_with - w2_base)
    return total


def dp_ep_shadow_csf_scale_bytes(
    world_size: int,
    *,
    checkpoint_tensors: Mapping[str, object],
    num_shadow_experts: int,
    layer_shadow_experts: Sequence[int] | None = None,
    text=TEXT_GEOMETRY,
) -> int:
    """Return padded compact-CSF sub-arena bytes added by DP-EP shadow slots."""
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 2:
        raise ValueError(f"world_size must be an integer >= 2, got {world_size!r}")
    if not isinstance(checkpoint_tensors, Mapping):
        raise ValueError("checkpoint_tensors must be a tensor metadata mapping")
    num_layers = int(text["num_hidden_layers"])
    budgets = _shadow_layer_budgets(
        num_shadow_experts=num_shadow_experts,
        layer_shadow_experts=layer_shadow_experts,
        num_layers=num_layers,
    )
    if not any(budgets):
        return 0
    w13_caps, w2_caps = dp_ep_shadow_csf_layer_capacities(
        checkpoint_tensors=checkpoint_tensors,
        num_shadow_experts=num_shadow_experts,
        layer_shadow_experts=budgets,
        text=text,
    )
    active_layers = [layer for layer, budget in enumerate(budgets) if budget > 0]
    encodings = {
        _shadow_csf_exception_count(
            checkpoint_tensors, f"layers.{layer}.ffn.experts.0.w3.scale"
        )[0]
        for layer in active_layers
    }
    if len(encodings) != 1:
        raise ValueError(
            f"checkpoint mixes compact CSF scale encodings across layers: {sorted(encodings)}"
        )
    quantization = "mxfp4" if next(iter(encodings)) == "mxfp4_csf_exceptions" else "nvfp4"
    return dp_ep_shadow_csf_scale_bytes_from_capacities(
        world_size,
        w13_caps=w13_caps,
        w2_caps=w2_caps,
        quantization=quantization,
        num_shadow_experts=num_shadow_experts,
        layer_shadow_experts=budgets,
        text=text,
    )

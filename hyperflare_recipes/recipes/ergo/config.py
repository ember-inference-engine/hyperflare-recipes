# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Amazon-FMR/Ergo text geometry, layer classification, and checkpoint quantization."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import stat

MAX_CHECKPOINT_CONFIG_BYTES = 16 << 20


def _identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _entry_identity(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (stat.S_IFMT(info.st_mode), *_identity(info))


def _unique_object(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate JSON field {key}")
        fields[key] = value
    return fields


def _finite_float(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number {text}")
    return number


def _reject_constant(text: str):
    raise ValueError(f"non-finite JSON number {text}")


def _read_checkpoint_config(metadata_path) -> object:
    """Read one Ergo checkpoint config.json from a bounded regular-file snapshot.

    Symlinks are rejected fail-closed: pure path syscalls cannot make both a
    followed target and its entry the final observation, so a stable symlink
    target or entry swap cannot be distinguished from a clean read.
    """
    path = Path(metadata_path) / "config.json"
    try:
        entry_before = os.lstat(path)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"{path}: checkpoint config cannot be inspected: {exc}") from exc
    if not stat.S_ISREG(entry_before.st_mode):
        raise ValueError(f"{path}: checkpoint config must be a regular non-symlink file")
    if entry_before.st_size > MAX_CHECKPOINT_CONFIG_BYTES:
        raise ValueError(f"{path}: checkpoint config exceeds 16 MiB")
    entry_identity = _identity(entry_before)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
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
                raise ValueError(f"{path}: checkpoint config exceeds 16 MiB")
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
        or _entry_identity(entry_after) != _entry_identity(entry_before)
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
    return payload


def _is_positive_int(value) -> bool:
    return type(value) is int and value > 0


def _is_nonnegative_int(value) -> bool:
    return type(value) is int and value >= 0


def _is_positive_finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


@dataclass(frozen=True)
class AttentionGeometry:
    """Per-layer grouped-query attention, rotary embedding, and sliding-window geometry."""

    heads: int
    kv_heads: int
    key_dim: int
    value_dim: int
    rotary_dim: int
    theta: float
    window: int
    global_attention_scale: float | None = None

    def local(self, shard) -> tuple[int, int]:
        shard.partition(self.heads)
        first, last = shard.replicated_partition(self.kv_heads)
        return self.heads // shard.world_size, last - first


@dataclass(frozen=True)
class ModelConfig:
    """Validated Amazon-FMR/Ergo checkpoint configuration."""

    text: dict
    quantization: dict | None
    expert_quantization: str
    draft: object | None = None

    @classmethod
    def load(cls, snapshot, *, draft_snapshot=None) -> ModelConfig:
        config = cls.from_dict(_read_checkpoint_config(snapshot))
        if draft_snapshot is not None:
            from .dspark_config import DSparkConfig

            config = replace(config, draft=DSparkConfig.load(draft_snapshot, config))
        return config

    @classmethod
    def from_dict(cls, config: dict) -> ModelConfig:
        if not isinstance(config, dict):
            raise ValueError("Ergo configuration must be a JSON object")
        if (
            config.get("model_type") != "ergo"
            or config.get("architectures") != ["ErgoForCausalLM"]
        ):
            raise ValueError("Ergo requires model_type='ergo' and architectures=['ErgoForCausalLM']")

        for field in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "moe_intermediate_size",
            "shared_intermediate_size",
            "num_experts",
            "num_experts_per_tok",
            "global_attention_every_n_layers",
            "max_position_embeddings",
            "vocab_size",
        ):
            if not _is_positive_int(config.get(field)):
                raise ValueError(f"Ergo requires a positive integer {field}")

        num_dense_blocks = config.get("num_dense_blocks")
        if not _is_nonnegative_int(num_dense_blocks) or num_dense_blocks > config["num_hidden_layers"]:
            raise ValueError("Ergo num_dense_blocks must be an integer within [0, num_hidden_layers]")
        if num_dense_blocks > 0 and not _is_positive_int(config.get("first_dense_intermediate_size")):
            raise ValueError("Ergo requires a positive integer first_dense_intermediate_size when num_dense_blocks > 0")
        if num_dense_blocks == 0 and config.get("first_dense_intermediate_size") is not None:
            if not _is_positive_int(config.get("first_dense_intermediate_size")):
                raise ValueError("Ergo first_dense_intermediate_size must be a positive integer when provided")

        if config["num_attention_heads"] % config["num_key_value_heads"]:
            raise ValueError("Ergo num_attention_heads must be divisible by num_key_value_heads")
        if config["num_experts_per_tok"] > config["num_experts"]:
            raise ValueError("Ergo num_experts_per_tok must not exceed num_experts")
        if not _is_positive_finite(config.get("moe_routed_scaling_factor")):
            raise ValueError("Ergo requires a positive finite moe_routed_scaling_factor")
        if config.get("moe_routing_method") != "sigmoid_topk":
            raise ValueError("Ergo requires moe_routing_method='sigmoid_topk'")
        if config.get("moe_expert_output_rms_norm") is not True:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=True")
        if config.get("moe_latent_size", 0) != 0:
            raise ValueError("Ergo does not support nonzero moe_latent_size")
        if config.get("tie_word_embeddings") is not False:
            raise ValueError("Ergo requires tie_word_embeddings=False")

        window = config.get("local_attention_window")
        if not _is_positive_int(window) or window % 128:
            raise ValueError("Ergo local_attention_window must be a positive multiple of 128")

        global_scale = config.get("global_attention_scale")
        if global_scale is not None and not _is_positive_finite(global_scale):
            raise ValueError("Ergo global_attention_scale must be None or a positive finite number")

        if not _is_positive_finite(config.get("rms_norm_eps")):
            raise ValueError("Ergo requires a positive finite rms_norm_eps")
        if not _is_positive_finite(config.get("rope_theta")):
            raise ValueError("Ergo requires a positive finite rope_theta")

        quant = config.get("quantization_config")
        if quant is None:
            expert_quantization = "bf16"
        elif isinstance(quant, dict):
            method = quant.get("quant_method")
            if method == "mxfp4":
                expert_quantization = "mxfp4"
            elif method == "mxfp8":
                if (
                    quant.get("activation_scheme") != "dynamic"
                    or quant.get("weight_block_size") != [1, 32]
                ):
                    raise ValueError(
                        "Ergo MXFP8 requires activation_scheme='dynamic' and weight_block_size=[1, 32]"
                    )
                expert_quantization = "mxfp8"
            else:
                raise ValueError(f"unsupported Ergo quantization_config quant_method: {method!r}")
        else:
            raise ValueError("Ergo quantization_config must be None or a JSON object")

        if expert_quantization in ("mxfp4", "mxfp8"):
            if config["hidden_size"] % 32 or config["moe_intermediate_size"] % 32:
                raise ValueError("Ergo MXFP4 and MXFP8 require hidden_size and moe_intermediate_size divisible by 32")

        return cls(
            text=dict(config),
            quantization=None if quant is None else dict(quant),
            expert_quantization=expert_quantization,
        )

    @property
    def layers(self) -> int:
        return self.text["num_hidden_layers"]

    @property
    def hidden(self) -> int:
        return self.text["hidden_size"]

    @property
    def vocabulary(self) -> int:
        return self.text["vocab_size"]

    @property
    def head_dim(self) -> int:
        return self.text["head_dim"]

    @property
    def eps(self) -> float:
        return float(self.text["rms_norm_eps"])

    @property
    def rope_theta(self) -> float:
        return float(self.text["rope_theta"])

    @property
    def num_dense_blocks(self) -> int:
        return self.text["num_dense_blocks"]

    @property
    def first_dense_intermediate_size(self) -> int:
        return self.text["first_dense_intermediate_size"]

    @property
    def moe_intermediate_size(self) -> int:
        return self.text["moe_intermediate_size"]

    @property
    def shared_intermediate_size(self) -> int:
        return self.text["shared_intermediate_size"]

    @property
    def num_experts(self) -> int:
        return self.text["num_experts"]

    @property
    def top_k(self) -> int:
        return self.text["num_experts_per_tok"]

    @property
    def routed_scaling_factor(self) -> float:
        return float(self.text["moe_routed_scaling_factor"])

    @property
    def sliding_window(self) -> int:
        return self.text["local_attention_window"]

    @property
    def global_attention_every_n_layers(self) -> int:
        return self.text["global_attention_every_n_layers"]

    @property
    def global_attention_scale(self) -> float | None:
        scale = self.text.get("global_attention_scale")
        return None if scale is None else float(scale)

    @property
    def max_position_embeddings(self) -> int:
        return self.text["max_position_embeddings"]

    def _check_layer(self, layer: int) -> None:
        if type(layer) is not int or not 0 <= layer < self.layers:
            raise ValueError(f"Ergo layer index {layer!r} is outside [0, {self.layers})")

    def is_local_layer(self, layer: int) -> bool:
        self._check_layer(layer)
        return (layer + 1) % self.global_attention_every_n_layers != 0

    def is_moe_layer(self, layer: int) -> bool:
        self._check_layer(layer)
        return layer >= self.num_dense_blocks

    def attention(self, layer: int) -> AttentionGeometry:
        is_local = self.is_local_layer(layer)
        return AttentionGeometry(
            heads=self.text["num_attention_heads"],
            kv_heads=self.text["num_key_value_heads"],
            key_dim=self.head_dim,
            value_dim=self.head_dim,
            rotary_dim=self.head_dim if is_local else 0,
            theta=self.rope_theta if is_local else 0.0,
            window=self.sliding_window if is_local else -1,
            global_attention_scale=None if is_local else self.global_attention_scale,
        )

    def validate_shard(self, shard) -> None:
        for layer in range(self.layers):
            self.attention(layer).local(shard)
        extents = [self.hidden, self.shared_intermediate_size, self.moe_intermediate_size]
        if self.num_dense_blocks > 0:
            extents.append(self.first_dense_intermediate_size)
        for extent in extents:
            shard.partition(extent, alignment=64)
        if self.expert_quantization in ("mxfp4", "mxfp8"):
            local_moe = self.moe_intermediate_size // shard.world_size
            local_hidden = self.hidden // shard.world_size
            if local_moe % 32 or local_hidden % 32:
                raise ValueError("Ergo MXFP4 and MXFP8 rank partitions must align to 32-element blocks")
        if self.draft is not None:
            self.draft.validate_shard(shard)

    def vocabulary_partition(self, shard) -> tuple[int, int, int]:
        width = (self.vocabulary + shard.world_size * 64 - 1) // (shard.world_size * 64) * 64
        return shard.rank * width, min((shard.rank + 1) * width, self.vocabulary), width

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Geometry and compression contracts for DeepSeek V4 Flash Vision."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import stat

MAX_CONFIG_BYTES = 16 << 20


def _identity(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON key: {name}")
        result[name] = value
    return result


def _reject_constant(text):
    raise ValueError(f"non-finite JSON number: {text}")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {text}")
    return value


def _read_config_snapshot(path: Path) -> dict:
    try:
        before_path = os.lstat(path)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"{path}: cannot read DeepSeek V4 config: {exc}") from exc
    if stat.S_ISLNK(before_path.st_mode) or not stat.S_ISREG(before_path.st_mode):
        raise ValueError(f"{path}: DeepSeek V4 config must be a regular non-symlink file")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = -1
    try:
        try:
            fd = os.open(path, flags)
        except OSError as exc:
            raise ValueError(f"{path}: cannot read DeepSeek V4 config: {exc}") from exc
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{path}: DeepSeek V4 config must be a regular file")
        identity = _identity(before)
        if identity != _identity(before_path):
            raise ValueError(f"{path}: DeepSeek V4 config changed while opening")
        if before.st_size > MAX_CONFIG_BYTES:
            raise ValueError(f"{path}: DeepSeek V4 config exceeds {MAX_CONFIG_BYTES} bytes")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(before.st_size + 1)
            after = os.fstat(stream.fileno())
        if len(raw) != before.st_size or _identity(after) != identity:
            raise ValueError(f"{path}: DeepSeek V4 config changed while reading")
        try:
            current = os.lstat(path)
        except OSError as exc:
            raise ValueError(f"{path}: DeepSeek V4 config changed while reading") from exc
        if (stat.S_ISLNK(current.st_mode)
                or not stat.S_ISREG(current.st_mode)
                or _identity(current) != identity):
            raise ValueError(f"{path}: DeepSeek V4 config changed while reading")
    finally:
        if fd >= 0:
            os.close(fd)
    try:
        data = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except (UnicodeDecodeError, RecursionError, ValueError) as exc:
        raise ValueError(f"{path}: invalid DeepSeek V4 config JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: DeepSeek V4 config JSON must be an object")
    return data

MODEL_ID = "deepseek-ai/DeepSeek-V4-Flash-Vision-Exp"
REVISION = "6821d6ad3681a4b137b066b76094fa82ebd0a380"


@dataclass(frozen=True)
class Compressor:
    layer: int
    ratio: int
    head_dim: int
    index: bool = False

    @property
    def prefix(self):
        return f"layer{self.layer}.{'index_' if self.index else ''}compressor"

    @property
    def overlap(self):
        return self.ratio == 4

    @property
    def state_shape(self):
        factor = 2 if self.overlap else 1
        return self.ratio * factor, self.head_dim * factor


@dataclass(frozen=True)
class DSparkConfig:
    layers: int
    block_size: int
    noise_token: int
    target_layers: tuple[int, ...]
    markov_rank: int
    experts: int
    top_k: int


@dataclass(frozen=True)
class ModelConfig:
    text: dict
    quantization: dict

    @classmethod
    def load(cls, snapshot):
        return cls.from_dict(_read_config_snapshot(Path(snapshot) / "config.json"))

    @classmethod
    def from_dict(cls, config):
        if config.get("model_type") != "deepseek_v4" or config.get("architectures") != [
            "DeepseekV4ForCausalLM"
        ]:
            raise ValueError("DeepSeek V4 requires DeepseekV4ForCausalLM")
        for name, expected in {
            "hidden_size": 4096,
            "num_hidden_layers": 43,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1024,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "vocab_size": 129280,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "num_hash_layers": 3,
            "scoring_func": "sqrtsoftplus",
            "index_n_heads": 64,
            "index_head_dim": 128,
            "index_topk": 512,
            "hc_mult": 4,
            "sliding_window": 128,
            "vision_n_layers": 32,
            "vision_dim": 1024,
            "vision_n_heads": 16,
            "vision_inter_dim": 2816,
            "vision_patch_size": 14,
            "vision_downsample_ratio": 3,
            "vision_max_n_token": 384,
            "num_nextn_predict_layers": 3,
            "dspark_markov_rank": 256,
        }.items():
            if config.get(name) != expected:
                raise ValueError(
                    f"DeepSeek V4 Flash Vision {name} requires {expected}, got {config.get(name)}"
                )
        quant = config["quantization_config"]
        if (
            quant.get("quant_method") != "fp8"
            or quant.get("weight_block_size") != [128, 128]
            or quant.get("scale_fmt") != "ue8m0"
            or config.get("expert_dtype") != "fp4"
            or quant.get("activation_scheme") != "dynamic"
        ):
            raise ValueError("DeepSeek V4 requires block-128 FP8 dense weights and native MXFP4 experts")
        result = cls(config, quant)
        ratios = config.get("compress_ratios", [])
        if (
            len(ratios) != result.layers + config["num_nextn_predict_layers"]
            or any(type(r) is not int or r not in (0, 4, 128) for r in ratios)
            or ratios[result.layers :] != [0] * config["num_nextn_predict_layers"]
        ):
            raise ValueError("DeepSeek V4 requires C4/C128 target compression and uncompressed DSpark stages")
        targets = config.get("dspark_target_layer_ids", [])
        noise = config.get("dspark_noise_token_id", -1)
        block = config.get("dspark_block_size", 0)
        if (
            type(block) is not int
            or block <= 0
            or type(noise) is not int
            or not 0 <= noise < config["vocab_size"]
            or not targets
            or any(type(i) is not int or not 0 <= i < result.layers for i in targets)
            or targets != sorted(set(targets))
        ):
            raise ValueError("DeepSeek V4 requires valid checkpoint-integrated DSpark metadata")
        return result

    @property
    def layers(self):
        return self.text["num_hidden_layers"]

    @property
    def draft(self):
        c = self.text
        return DSparkConfig(
            c["num_nextn_predict_layers"],
            c["dspark_block_size"],
            c["dspark_noise_token_id"],
            tuple(c["dspark_target_layer_ids"]),
            c["dspark_markov_rank"],
            c["n_routed_experts"],
            c["num_experts_per_tok"],
        )

    @property
    def compressors(self):
        result = []
        for layer, ratio in enumerate(self.text["compress_ratios"][: self.layers]):
            if ratio:
                result.append(Compressor(layer, ratio, self.text["head_dim"]))
            if ratio == 4:
                result.append(Compressor(layer, ratio, self.text["index_head_dim"], index=True))
        return tuple(result)

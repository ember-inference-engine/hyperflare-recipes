# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for DeepSeek V4.1 --language-model-only parameter, SM103, and tuning-payload gating."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, VisionParameters

from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _build_tuning_payload,
    _default_parameters,
    _weight_declaration_components,
)
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from hyperflare_recipes.recipes.deepseek41.sm103 import ExpertPlacement, SM103Config


def test_language_model_only_validation_and_sm103_rejection():
    base = RECIPE.parameters
    ctx4 = ParameterContext(recipe=RECIPE, world_size=4)
    lm_only = replace(base, vision=VisionParameters(separable_encoder=True, language_model_only=True))
    lm_only.validate(ctx4)

    bad_img = replace(
        base,
        vision=VisionParameters(separable_encoder=True, language_model_only=True, image_concurrency=2),
    )
    with pytest.raises(UsageError, match="--image-concurrency"):
        bad_img.validate(ctx4)
    with pytest.raises(ValueError, match="--image-concurrency"):
        PreparationConfig(parameters=bad_img, devices=(0, 1, 2, 3))

    with pytest.raises(TypeError, match="language_model_only"):
        PreparationConfig(
            parameters=replace(
                base,
                vision=VisionParameters(separable_encoder=True, language_model_only=1),  # type: ignore[arg-type]
            ),
            devices=(0, 1, 2, 3),
        )

    sm103_gpu = SimpleNamespace(capability=(10, 3), total_bytes=96 << 30, integrated=False)
    sm103_ctx = ParameterContext(recipe=RECIPE, world_size=1, gpus=(sm103_gpu,))
    with pytest.raises(UsageError, match="reference SM103 preparation does not support --language-model-only"):
        lm_only.validate(sm103_ctx)

    sm103_cfg = SM103Config(placements=(("layer0", ExpertPlacement(experts=1, host=(), hbm=(0,))),))
    with pytest.raises(ValueError, match="reference SM103 preparation does not support --language-model-only"):
        PreparationConfig(
            parameters=replace(
                _default_parameters(),
                vision=VisionParameters(separable_encoder=True, language_model_only=True),
            ),
            devices=(0,),
            kernel_cache="/tmp/sm103-cache",
            sm103=sm103_cfg,
        )


def test_build_tuning_payload_and_weight_declaration_components(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    manifest = SimpleNamespace(shards=[SimpleNamespace(header_sha256="abc123")])
    shard = SimpleNamespace(world_size=4)

    lm_cfg = PreparationConfig(
        parameters=replace(
            _default_parameters(),
            vision=VisionParameters(separable_encoder=True, language_model_only=True),
        ),
        devices=(0, 1, 2, 3),
    )
    vlm_cfg = PreparationConfig(parameters=_default_parameters(), devices=(0, 1, 2, 3))

    lm_payload = _build_tuning_payload(tmp_path, manifest, shard, lm_cfg)
    vlm_payload = _build_tuning_payload(tmp_path, manifest, shard, vlm_cfg)
    assert lm_payload["language_model_only"] is True
    assert "language_model_only" not in vlm_payload

    weights_no_vis = SimpleNamespace(vision=None, replicated_attention=None, narrow=None)
    weights_vis = SimpleNamespace(vision={"image_start": 1}, replicated_attention=object(), narrow=object())
    assert _weight_declaration_components(weights_no_vis) == ("embedding", "norm", "head", "draft")
    assert _weight_declaration_components(weights_vis) == (
        "embedding", "norm", "head", "vision", "draft", "replicated_attention", "narrow",
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Finite strided activation trials for blockscaled GEMM preparation."""

import inspect

import torch
from b12x.preparation import PreparedCall


def _accepts_live_tokens(fn) -> bool:
    try:
        params = inspect.signature(fn).parameters
        return "live_tokens" in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
    except (TypeError, ValueError):
        return False


def benchmark_call(state, *, inputs, values, scales, gain, bias, weight,
                   selected_workspace, activation_scale=None, live_tokens=None):
    operands = inputs()
    storage = selected_workspace(state.required_workspace)
    live = (
        torch.tensor([int(live_tokens)], dtype=torch.int32, device=operands.source.device)
        if (live_tokens is not None and _accepts_live_tokens(state.run))
        else None
    )

    def run():
        if live is not None:
            state.run(operands.source, values, scales, gain, out=operands.output, workspace=storage,
                      activation_scale=activation_scale, live_tokens=live)
        else:
            state.run(operands.source, values, scales, gain, out=operands.output, workspace=storage,
                      activation_scale=activation_scale)
        if bias is not None:
            operands.output.add_(bias)
        return operands.output

    owners = (operands, storage, weight) if live is None else (operands, storage, weight, live)
    return PreparedCall(run=run, produce=operands.produce,
                        output=operands.output, owners=owners)

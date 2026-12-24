# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Private activation trials for BF16 projection backend selection."""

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


def benchmark_call(state, *, inputs, weight, bias, live_tokens=None):
    operands = inputs()
    if live_tokens is not None and _accepts_live_tokens(state.run):
        live = torch.tensor(
            [int(live_tokens)], dtype=torch.int32, device=operands.source.device
        )
        return PreparedCall(
            run=lambda: state.run(
                operands.source, weight, out=operands.output, bias=bias, live_tokens=live
            ),
            produce=operands.produce,
            output=operands.output,
            owners=(operands, weight, bias, live),
        )
    return PreparedCall(
        run=lambda: state.run(operands.source, weight, out=operands.output, bias=bias),
        produce=operands.produce, output=operands.output,
        owners=(operands, weight, bias),
    )

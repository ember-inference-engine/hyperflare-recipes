# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional adapter for b12x's single-launch fused activation + MXFP8 quantizer.

`b12x` ships an SM120 CuTe-DSL kernel (`FusedActMxfp8Kernel`) that computes a
BF16 gated activation and quantizes the BF16-rounded result into dense-MXFP8
value and UE8M0 scale storage in one launch. The kernel lives in the private
``b12x.quantization.mxfp8._fused_act_mxfp8`` module at the pinned b12x
revision, so this adapter feature-detects it, maps the recipe SwiGLU contract
onto the kernel parameters, and checks the storage shapes without changing the
existing quantizer path. Callers keep the existing `hyperconnection.run_swiglu`
plus MXFP8 row-quantization path whenever the kernel, device, shape, or
activation semantics are unsupported.

The pinned base kernel implements plain `silu_and_mul` and clamped `swigluoai`,
but not `round_silu`, `clamp_after_silu`, `sigmoid_div_rn`, or device-side
`live_tokens` gating. The newer kernel signature used by flashinfer-lil's
transparent SwiGLU route exposes those keywords plus independent
`incoming_pdl`/`release_dependents` flags; this adapter feature-detects the
actual callable signatures and only forwards those keywords when present,
otherwise reporting the configuration as unsupported so callers keep the
staged path. A finite SwiGLU limit maps to the kernel's `swigluoai` activation
with the caller's `swiglu_alpha` and `swiglu_beta` (DeepSeek V4.1 uses
``alpha=1``, ``beta=0``, and ``limit=10``), while an unclamped ordinary SwiGLU
maps to ``silu_and_mul``. The wrapper defaults to the kernel's fast-math
sigmoid and swizzled 128x4 scale layout to match the prepared MXFP8 GEMM
storage contract.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import importlib
import inspect
import math
import struct
from typing import Any

FUSED_ACT_MODULE = "b12x.quantization.mxfp8._fused_act_mxfp8"
FUSED_ACT_ROUTE_MODULE = "b12x._lib.quant.mxfp8_rows"
FUSED_ACT_SCALE_LAYOUTS = ("swizzled_128x4", "linear")
FUSED_ACT_W13_LAYOUTS = ("w13", "w31")
FUSED_ACT_MIN_INTERMEDIATE = 64
FUSED_ACT_MAX_INTERMEDIATE = 32768
FUSED_ACT_MAX_M = (1 << 31) - 1 - 128 - 4096

# Maps to the pinned kernel's `swigluoai` validation, where `limit` must be a
# positive finite float32 and `alpha`/`beta` must be finite float32 values.
_SWIGLUOAI_ACTIVATION = "swigluoai"
_PLAIN_SWIGLU_ACTIVATION = "silu_and_mul"
_SUPPORTED_ACTIVATIONS = (_PLAIN_SWIGLU_ACTIVATION, _SWIGLUOAI_ACTIVATION)
_COMPILED_BUNDLE_FIELDS = (
    "max_m",
    "intermediate_size",
    "activation",
    "w13_layout",
    "scale_layout",
    "emit_act",
    "emit_scale_rows",
    "fast_math",
    "use_pdl",
    "device_ordinal",
)
def _explicit_signature_kwargs(fn: Any) -> frozenset[str]:
    """Return named keyword parameters (ignoring opaque ``**kwargs`` catch-alls)."""
    try:
        parameters = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return frozenset()
    return frozenset(
        parameter.name
        for parameter in parameters
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )


@dataclass(frozen=True)
class FusedActKernelFeatures:
    """Feature-detected extension surface of the installed fused-act kernel.

    ``public_swiglu_route`` is true when the installed b12x build exposes the
    transparent ``swiglu_quantize_rows`` -> ``FusedActMxfp8Kernel`` route from
    flashinfer-lil #113. Recipes must prefer that route over a separate direct
    companion plan because it owns exact ``sigmoid_div_rn``/PDL/live-token
    parity for every eligible shape.
    """

    round_silu_clamp: bool = False
    sigmoid_div_rn: bool = False
    live_tokens: bool = False
    independent_pdl: bool = False
    public_swiglu_route: bool = False

    @property
    def extended(self) -> bool:
        return (
            self.round_silu_clamp
            or self.sigmoid_div_rn
            or self.live_tokens
            or self.independent_pdl
        )


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def _require_int(name: str, value: object, *, minimum: int, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        bound = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name} must be an integer in {bound}, got {value!r}")
    return value


def _require_float32(
    name: str,
    value: object,
    *,
    allow_infinity: bool = False,
    positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        finite_float = float(value)
        narrowed = struct.unpack("f", struct.pack("f", finite_float))[0]
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} overflows float32, got {value!r}") from exc
    if math.isnan(narrowed) or (not allow_infinity and not math.isfinite(narrowed)):
        raise ValueError(f"{name} must be a finite float32, got {value!r}")
    if positive and not (narrowed > 0.0):
        raise ValueError(f"{name} must be > 0 in float32, got {value!r}")
    if not math.isfinite(narrowed):
        if narrowed > 0.0 and allow_infinity:
            return narrowed
        raise ValueError(f"{name} must be finite or +infinity, got {value!r}")
    return float(narrowed)


def _require_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _compiled_bundle_specialization(compiled: Any) -> dict[str, Any]:
    """Return validated specialization fields from a compiled b12x bundle."""
    missing = [name for name in _COMPILED_BUNDLE_FIELDS if not hasattr(compiled, name)]
    if missing:
        raise TypeError(
            "compiled must be a bundle returned by compile_fused_act_bundle; "
            f"missing attributes: {', '.join(missing)}"
        )
    spec = {name: getattr(compiled, name) for name in _COMPILED_BUNDLE_FIELDS}
    for name in ("max_m", "intermediate_size", "device_ordinal"):
        if type(spec[name]) is not int:
            raise TypeError(
                f"compiled bundle {name} must be an int, got {type(spec[name]).__name__}"
            )
    for name in ("activation", "w13_layout", "scale_layout"):
        if not isinstance(spec[name], str):
            raise TypeError(
                f"compiled bundle {name} must be a str, got {type(spec[name]).__name__}"
            )
    for name in ("emit_act", "emit_scale_rows", "fast_math", "use_pdl"):
        if type(spec[name]) is not bool:
            raise TypeError(
                f"compiled bundle {name} must be a bool, got {type(spec[name]).__name__}"
            )
    return spec


def _tensor_geometry(x: Any) -> tuple[int, int] | None:
    """Return ``(rows, width)`` for a 2D tensor-like object, or None for opaque inputs."""
    shape = getattr(x, "shape", None)
    if shape is None:
        return None
    try:
        if len(shape) != 2:
            return None
        rows, width = shape
    except TypeError:
        return None
    if type(rows) is not int or type(width) is not int:
        return None
    return rows, width


def load_fused_act_module(module: Any = None) -> Any | None:
    """Return the b12x fused-act module, or ``None`` when this b12x lacks it."""
    if module is not None:
        candidate = module
    else:
        try:
            candidate = importlib.import_module(FUSED_ACT_MODULE)
        except ImportError:
            return None
    required = (
        "compile_fused_act_mxfp8",
        "launch_fused_act_mxfp8",
        "fused_act_mxfp8_supported",
        "fused_act_mxfp8_scale_shape",
    )
    if not all(callable(getattr(candidate, name, None)) for name in required):
        return None
    return candidate


def fused_act_available(module: Any = None) -> bool:
    """Return whether the installed b12x provides the private fused-act module."""
    return load_fused_act_module(module) is not None


def public_swiglu_route_available() -> bool:
    """Return whether installed b12x transparently routes SwiGLU rows through FusedAct.

    flashinfer-lil #113 adds ``_swiglu_mxfp8_fused_act_route_eligible`` and
    ``_get_fused_act_swiglu_mxfp8_rows_quant`` to the public SwiGLU rows
    quantizer implementation. When both exist, ``blockscaled.run_swiglu_down``
    already dispatches to ``FusedActMxfp8Kernel`` with exact math, live-token
    gating and independent PDL flags, so the recipe must not shadow it with a
    separate companion plan.
    """
    try:
        route_module = importlib.import_module(FUSED_ACT_ROUTE_MODULE)
    except ImportError:
        return False
    return all(
        callable(getattr(route_module, name, None))
        for name in (
            "_swiglu_mxfp8_fused_act_route_eligible",
            "_get_fused_act_swiglu_mxfp8_rows_quant",
        )
    )


def _device_ordinal(device: Any) -> int | None:
    if type(device) is int and device >= 0:
        return device
    index = getattr(device, "index", None)
    if type(index) is int and index >= 0:
        return index
    if isinstance(device, str):
        tail = device.rsplit(":", 1)[-1]
        if tail.isdigit():
            return int(tail)
    return None


def fused_act_pdl_enabled(device_ordinal: int | None = None) -> bool:
    """Resolve b12x's SM120 decode PDL default for the fused-act launch.

    The extended kernel separates ``incoming_pdl`` from ``release_dependents``
    and leaves both false when PDL is not desired; the base kernel has one
    ``use_pdl`` flag. b12x exposes ``sm120_decode_pdl_default`` to choose that
    policy. When the helper is unavailable (a package without it or a CPU-only
    test environment), preserve the historical ``use_pdl=True`` default.
    """
    try:
        from b12x._lib.utils.pdl import sm120_decode_pdl_default
    except ImportError:
        return True
    try:
        return bool(sm120_decode_pdl_default(device_ordinal))
    except (AssertionError, RuntimeError, TypeError, ValueError):
        return False


def fused_act_pdl_enabled_for_device(device: Any) -> bool:
    """Resolve the PDL policy for a torch-style device, string, or ordinal."""
    return fused_act_pdl_enabled(_device_ordinal(device))


def fused_act_pdl_compile_launch_kwargs(
    device_ordinal: int | None = None, *, features: FusedActKernelFeatures | None = None
) -> dict[str, bool]:
    """Return matching PDL keywords for fused-act compile and launch calls.

    On the independent-PDL signature this uses ``use_pdl=False`` and routes the
    resolved policy through ``incoming_pdl`` while keeping
    ``release_dependents=False``, matching the blockscaled SwiGLU-down plan.
    On the base signature it maps the policy to the single ``use_pdl`` flag.
    """
    pdl = fused_act_pdl_enabled(device_ordinal)
    resolved = features if features is not None else fused_act_kernel_features()
    if resolved is not None and resolved.independent_pdl:
        return {
            "use_pdl": False,
            "incoming_pdl": bool(pdl),
            "release_dependents": False,
        }
    return {"use_pdl": bool(pdl)}


def fused_act_pdl_kwargs_for_device(device: Any) -> dict[str, bool]:
    """Return PDL compile/launch keywords for a torch-style device or ordinal."""
    return fused_act_pdl_compile_launch_kwargs(_device_ordinal(device))


def fused_act_kernel_features(module: Any = None) -> FusedActKernelFeatures | None:
    """Return the installed kernel's optional ABI surface, or ``None`` when absent."""
    loaded = load_fused_act_module(module)
    if loaded is None:
        return None
    compile_kwargs = _explicit_signature_kwargs(loaded.compile_fused_act_mxfp8)
    launch_kwargs = _explicit_signature_kwargs(loaded.launch_fused_act_mxfp8)
    support_kwargs = _explicit_signature_kwargs(
        getattr(loaded, "fused_act_mxfp8_supported", None)
    )
    round_silu_clamp = (
        {"round_silu", "clamp_after_silu"} <= compile_kwargs
        and {"round_silu", "clamp_after_silu"} <= launch_kwargs
        and {"round_silu", "clamp_after_silu"} <= support_kwargs
    )
    return FusedActKernelFeatures(
        round_silu_clamp=round_silu_clamp,
        sigmoid_div_rn=(
            "sigmoid_div_rn" in compile_kwargs
            and "sigmoid_div_rn" in launch_kwargs
        ),
        live_tokens=(
            "has_live_tokens" in compile_kwargs
            and "live_tokens" in launch_kwargs
        ),
        independent_pdl=(
            {"incoming_pdl", "release_dependents"} <= compile_kwargs
            and {"incoming_pdl", "release_dependents"} <= launch_kwargs
        ),
        public_swiglu_route=public_swiglu_route_available(),
    )


@dataclass(frozen=True)
class FusedActSwiGLUParams:
    """Kernel activation arguments equivalent to a recipe SwiGLU invocation."""

    activation: str
    swiglu_limit: float | None = None
    swiglu_alpha: float | None = None
    swiglu_beta: float | None = None
    round_silu: bool = False
    clamp_after_silu: bool = False

    def as_kwargs(self) -> dict[str, float | str | bool | None]:
        kwargs: dict[str, float | str | bool | None] = {
            "activation": self.activation,
            "swiglu_limit": self.swiglu_limit,
            "swiglu_alpha": self.swiglu_alpha,
            "swiglu_beta": self.swiglu_beta,
        }
        if self.round_silu:
            kwargs["round_silu"] = True
        if self.clamp_after_silu:
            kwargs["clamp_after_silu"] = True
        return kwargs


def map_swiglu_parameters(
    *,
    limit: float = float("inf"),
    round_silu: bool = False,
    clamp_after_silu: bool = False,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    allow_extended: bool = False,
) -> FusedActSwiGLUParams | None:
    """Map recipe SwiGLU parameters to fused-act kernel parameters, or ``None`` if unsupported.

    On the base kernel ``round_silu`` and ``clamp_after_silu`` have no fused-act
    equivalent and return ``None``. When ``allow_extended`` is true (the
    installed kernel advertises those keywords) a finite clamped SwiGLU may set
    either flag. A positive finite ``limit`` maps to ``swigluoai`` with the
    caller's finite ``swiglu_alpha``/``swiglu_beta``. An infinite ``limit``
    maps to ``silu_and_mul`` only for ordinary SwiGLU (``alpha=1, beta=0``);
    non-default affine SwiGLU without a finite clamp has no equivalent in the
    pinned kernel.
    """
    if type(allow_extended) is not bool:
        raise TypeError(
            f"allow_extended must be a bool, got {type(allow_extended).__name__}"
        )
    if type(round_silu) is not bool:
        raise TypeError(f"round_silu must be a bool, got {type(round_silu).__name__}")
    if type(clamp_after_silu) is not bool:
        raise TypeError(f"clamp_after_silu must be a bool, got {type(clamp_after_silu).__name__}")
    bounded_limit = _require_float32("limit", limit, allow_infinity=True, positive=True)
    alpha = _require_float32("swiglu_alpha", swiglu_alpha) if swiglu_alpha is not None else 1.0
    beta = _require_float32("swiglu_beta", swiglu_beta) if swiglu_beta is not None else 0.0
    if (round_silu or clamp_after_silu) and (
        not allow_extended or not math.isfinite(bounded_limit)
    ):
        return None
    if not math.isfinite(bounded_limit):
        if alpha == 1.0 and beta == 0.0:
            return FusedActSwiGLUParams(_PLAIN_SWIGLU_ACTIVATION)
        return None
    return FusedActSwiGLUParams(
        _SWIGLUOAI_ACTIVATION, bounded_limit, alpha, beta,
        round_silu=round_silu, clamp_after_silu=clamp_after_silu,
    )


def fused_act_storage_shapes(
    m: int,
    intermediate_size: int,
    *,
    scale_layout: str = "swizzled_128x4",
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return ``(values, scale_rows, scale_mma)`` shapes for FusedActMxfp8Kernel storage.

    For ``swizzled_128x4`` the third shape is the canonical 6D MMA-scale layout
    consumed by b12x MXFP8 dense GEMMs, matching
    ``mxfp8.dense_rows_storage_shapes(m, intermediate_size)``. For ``linear``
    the third shape is the compact 2D ``[m, intermediate_size // 32]`` scale
    matrix.
    """
    _require_int("m", m, minimum=0, maximum=FUSED_ACT_MAX_M)
    _require_int(
        "intermediate_size",
        intermediate_size,
        minimum=FUSED_ACT_MIN_INTERMEDIATE,
        maximum=FUSED_ACT_MAX_INTERMEDIATE,
    )
    if intermediate_size % 64 != 0:
        raise ValueError(
            f"intermediate_size must be divisible by 64, got {intermediate_size!r}"
        )
    if scale_layout not in FUSED_ACT_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {FUSED_ACT_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    groups_k = intermediate_size // 32
    values = (m, intermediate_size)
    scale_rows = (1, m, groups_k)
    if scale_layout == "linear":
        scale_mma = (m, groups_k)
    else:
        row_tiles = 0 if m == 0 else _align_up(m, 128) // 128
        k_tiles = (groups_k + 3) // 4
        scale_mma = (1, row_tiles, k_tiles, 32, 4, 4)
    return values, scale_rows, scale_mma


def supports_fused_act_mxfp8(
    *,
    m: int,
    intermediate_size: int,
    device: Any = None,
    activation: str = _PLAIN_SWIGLU_ACTIVATION,
    w13_layout: str = "w13",
    scale_layout: str = "swizzled_128x4",
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    round_silu: bool = False,
    clamp_after_silu: bool = False,
    sigmoid_div_rn: bool | None = None,
    live_tokens_gating: bool = False,
    module: Any = None,
) -> bool:
    """Return whether the installed b12x fused-act kernel supports this configuration."""
    loaded = load_fused_act_module(module)
    if loaded is None:
        return False
    features = fused_act_kernel_features(loaded)
    if features is None:
        return False
    if (round_silu or clamp_after_silu) and not features.round_silu_clamp:
        return False
    if sigmoid_div_rn is not None and not features.sigmoid_div_rn:
        return False
    if live_tokens_gating and not features.live_tokens:
        return False
    if not (type(m) is int and type(intermediate_size) is int):
        return False
    if w13_layout not in FUSED_ACT_W13_LAYOUTS or scale_layout not in FUSED_ACT_SCALE_LAYOUTS:
        return False
    try:
        if device is not None:
            device_supported = getattr(loaded, "is_supported", None)
            if callable(device_supported) and not device_supported(device):
                return False
        elif callable(getattr(loaded, "is_supported", None)):
            if not loaded.is_supported():
                return False
        support_kwargs = {
            "m": m,
            "intermediate_size": intermediate_size,
            "activation": activation,
            "w13_layout": w13_layout,
            "scale_layout": scale_layout,
            "swiglu_limit": swiglu_limit,
            "swiglu_alpha": swiglu_alpha,
            "swiglu_beta": swiglu_beta,
        }
        if features.round_silu_clamp and (
            round_silu is not False or clamp_after_silu is not False
        ):
            support_kwargs["round_silu"] = bool(round_silu)
            support_kwargs["clamp_after_silu"] = bool(clamp_after_silu)
        return bool(loaded.fused_act_mxfp8_supported(**support_kwargs))
    except (TypeError, ValueError, RuntimeError, AttributeError):
        return False


def supports_swiglu_fused_act(
    *,
    m: int,
    intermediate_size: int,
    device: Any = None,
    w13_layout: str = "w13",
    scale_layout: str = "swizzled_128x4",
    limit: float = float("inf"),
    round_silu: bool = False,
    clamp_after_silu: bool = False,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    live_tokens_gating: bool = False,
    module: Any = None,
) -> bool:
    """Return whether a recipe SwiGLU invocation can use the fused-act kernel."""
    features = fused_act_kernel_features(module)
    use_extended = bool(
        features is not None
        and features.round_silu_clamp
        and (round_silu or clamp_after_silu)
    )
    params = map_swiglu_parameters(
        limit=limit,
        round_silu=round_silu,
        clamp_after_silu=clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        allow_extended=use_extended,
    )
    if params is None:
        return False
    if live_tokens_gating and not (
        features is not None and features.live_tokens
    ):
        return False
    return supports_fused_act_mxfp8(
        m=m,
        intermediate_size=intermediate_size,
        device=device,
        activation=params.activation,
        w13_layout=w13_layout,
        scale_layout=scale_layout,
        swiglu_limit=params.swiglu_limit,
        swiglu_alpha=params.swiglu_alpha,
        swiglu_beta=params.swiglu_beta,
        round_silu=params.round_silu,
        clamp_after_silu=params.clamp_after_silu,
        live_tokens_gating=live_tokens_gating,
        module=module,
    )


def fused_act_swiglu_params(
    *,
    rows: int,
    width: int,
    padded_k: int | None = None,
    limit: float = float("inf"),
    round_silu: bool = False,
    clamp_after_silu: bool = False,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    allow_extended: bool = False,
) -> FusedActSwiGLUParams | None:
    """Validate the recipe shape/semantics and return translated kernel parameters.

    This is a pure check over the caller's row/width geometry and SwiGLU
    semantics; it does not query the device or installed b12x module. Returns
    ``None`` when the shape or activation requires the staged fallback path.
    """
    if type(rows) is not int or rows < 1 or rows > FUSED_ACT_MAX_M:
        return None
    if type(width) is not int or width < FUSED_ACT_MIN_INTERMEDIATE or width > FUSED_ACT_MAX_INTERMEDIATE:
        return None
    if width % 64 != 0:
        return None
    if padded_k is not None and (type(padded_k) is not int or padded_k != width):
        return None
    try:
        return map_swiglu_parameters(
            limit=limit,
            round_silu=round_silu,
            clamp_after_silu=clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            allow_extended=allow_extended,
        )
    except (TypeError, ValueError):
        return None


def resolve_fused_act_swiglu(
    *,
    rows: int,
    width: int,
    padded_k: int | None = None,
    device: Any = None,
    w13_layout: str = "w13",
    scale_layout: str = "swizzled_128x4",
    limit: float = float("inf"),
    round_silu: bool = False,
    clamp_after_silu: bool = False,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    live_tokens_gating: bool = False,
    module: Any = None,
) -> FusedActSwiGLUParams | None:
    """Return translated fused-act parameters when shape, semantics, and capability all hold."""
    features = fused_act_kernel_features(module)
    use_extended = bool(
        features is not None
        and features.round_silu_clamp
        and (round_silu or clamp_after_silu)
    )
    params = fused_act_swiglu_params(
        rows=rows,
        width=width,
        padded_k=padded_k,
        limit=limit,
        round_silu=round_silu,
        clamp_after_silu=clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        allow_extended=use_extended,
    )
    if params is None:
        return None
    if live_tokens_gating and not (
        features is not None and features.live_tokens
    ):
        return None
    if not supports_fused_act_mxfp8(
        m=rows,
        intermediate_size=width,
        device=device,
        activation=params.activation,
        w13_layout=w13_layout,
        scale_layout=scale_layout,
        swiglu_limit=params.swiglu_limit,
        swiglu_alpha=params.swiglu_alpha,
        swiglu_beta=params.swiglu_beta,
        round_silu=params.round_silu,
        clamp_after_silu=params.clamp_after_silu,
        live_tokens_gating=live_tokens_gating,
        module=module,
    ):
        return None
    return params


def _stream_scope(stream: Any):
    if stream is None:
        return nullcontext()
    import torch

    return torch.cuda.stream(stream)


def require_fused_act_module(module: Any = None) -> Any:
    loaded = load_fused_act_module(module)
    if loaded is None:
        raise RuntimeError(
            "installed b12x does not provide the FusedActMxfp8Kernel adapter module; "
            "use the staged SwiGLU + MXFP8 row-quantization path"
        )
    return loaded


def compile_fused_act_bundle(
    *,
    device_ordinal: int,
    max_m: int,
    intermediate_size: int,
    activation: str = _PLAIN_SWIGLU_ACTIVATION,
    w13_layout: str = "w13",
    scale_layout: str = "swizzled_128x4",
    emit_act: bool = False,
    emit_scale_rows: bool = True,
    fast_math: bool = True,
    use_pdl: bool = True,
    round_silu: bool = False,
    clamp_after_silu: bool = False,
    sigmoid_div_rn: bool = False,
    has_live_tokens: bool = False,
    incoming_pdl: bool = False,
    release_dependents: bool = False,
    module: Any = None,
) -> Any:
    """Compile and retain one immutable fused-act bundle for ``max_m`` rows.

    Defaults match the replacement target: activation BF16 output is not
    materialized (``emit_act=False``), compact row scales are written for
    callers that stage them (``emit_scale_rows=True``), and fast-math sigmoid
    matches the existing staged SwiGLU quantizer.
    """
    if type(device_ordinal) is not int or device_ordinal < 0:
        raise ValueError(
            f"device_ordinal must be a non-negative integer, got {device_ordinal!r}"
        )
    _require_int("max_m", max_m, minimum=1, maximum=FUSED_ACT_MAX_M)
    _require_int(
        "intermediate_size",
        intermediate_size,
        minimum=FUSED_ACT_MIN_INTERMEDIATE,
        maximum=FUSED_ACT_MAX_INTERMEDIATE,
    )
    if intermediate_size % 64 != 0:
        raise ValueError(
            f"intermediate_size must be divisible by 64, got {intermediate_size!r}"
        )
    if activation not in _SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"activation must be one of {_SUPPORTED_ACTIVATIONS}, got {activation!r}"
        )
    if w13_layout not in FUSED_ACT_W13_LAYOUTS:
        raise ValueError(
            f"w13_layout must be one of {FUSED_ACT_W13_LAYOUTS}, got {w13_layout!r}"
        )
    if scale_layout not in FUSED_ACT_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {FUSED_ACT_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    _require_bool("emit_act", emit_act)
    _require_bool("emit_scale_rows", emit_scale_rows)
    _require_bool("fast_math", fast_math)
    _require_bool("use_pdl", use_pdl)
    _require_bool("round_silu", round_silu)
    _require_bool("clamp_after_silu", clamp_after_silu)
    _require_bool("sigmoid_div_rn", sigmoid_div_rn)
    _require_bool("has_live_tokens", has_live_tokens)
    _require_bool("incoming_pdl", incoming_pdl)
    _require_bool("release_dependents", release_dependents)
    if use_pdl and (incoming_pdl or release_dependents):
        raise ValueError(
            "use_pdl=True cannot be combined with incoming_pdl or release_dependents"
        )
    if emit_act:
        raise ValueError(
            "emit_act=True is unsupported by this adapter; launch_fused_act_mxfp8 "
            "only binds quantized MXFP8 storage (pass emit_act=False)"
        )
    loaded = require_fused_act_module(module)
    features = fused_act_kernel_features(loaded)
    if features is None:
        raise RuntimeError("installed b12x fused-act module disappeared")
    if (round_silu or clamp_after_silu) and not features.round_silu_clamp:
        raise ValueError(
            "installed fused-act kernel does not support round_silu/clamp_after_silu"
        )
    if sigmoid_div_rn and not features.sigmoid_div_rn:
        raise ValueError(
            "installed fused-act kernel does not support sigmoid_div_rn"
        )
    if has_live_tokens and not features.live_tokens:
        raise ValueError(
            "installed fused-act kernel does not support has_live_tokens"
        )
    if (incoming_pdl or release_dependents) and not features.independent_pdl:
        raise ValueError(
            "installed fused-act kernel does not support independent PDL flags"
        )
    compile_kwargs = dict(
        max_m=max_m,
        intermediate_size=intermediate_size,
        activation=activation,
        w13_layout=w13_layout,
        scale_layout=scale_layout,
        emit_act=bool(emit_act),
        emit_scale_rows=bool(emit_scale_rows),
        fast_math=bool(fast_math),
        use_pdl=bool(use_pdl),
        device_ordinal=device_ordinal,
    )
    if features.round_silu_clamp:
        compile_kwargs["round_silu"] = round_silu
        compile_kwargs["clamp_after_silu"] = clamp_after_silu
    if features.sigmoid_div_rn:
        compile_kwargs["sigmoid_div_rn"] = sigmoid_div_rn
    if features.live_tokens:
        compile_kwargs["has_live_tokens"] = has_live_tokens
    if features.independent_pdl:
        compile_kwargs["incoming_pdl"] = incoming_pdl
        compile_kwargs["release_dependents"] = release_dependents
    bundle = loaded.compile_fused_act_mxfp8(**compile_kwargs)
    spec = _compiled_bundle_specialization(bundle)
    expected = {
        "max_m": max_m,
        "intermediate_size": intermediate_size,
        "activation": activation,
        "w13_layout": w13_layout,
        "scale_layout": scale_layout,
        "emit_act": emit_act,
        "emit_scale_rows": emit_scale_rows,
        "fast_math": fast_math,
        "use_pdl": use_pdl,
        "device_ordinal": device_ordinal,
    }
    extended_expected = {
        "round_silu": round_silu,
        "clamp_after_silu": clamp_after_silu,
        "sigmoid_div_rn": sigmoid_div_rn,
        "has_live_tokens": has_live_tokens,
        "incoming_pdl": incoming_pdl,
        "release_dependents": release_dependents,
    }
    mismatched = [name for name, value in expected.items() if spec[name] != value]
    for name, value in extended_expected.items():
        if hasattr(bundle, name):
            got = getattr(bundle, name)
            if type(got) is not bool:
                raise TypeError(
                    f"compiled bundle {name} must be a bool, got {type(got).__name__}"
                )
            if got != value:
                mismatched.append(name)
        elif value:
            raise RuntimeError(
                f"compiled bundle is missing requested specialization field {name}"
            )
    if mismatched:
        raise RuntimeError(
            "compiled fused-act bundle specialization mismatch for: "
            + ", ".join(mismatched)
        )
    return bundle


def launch_fused_act_mxfp8(
    x: Any,
    values: Any,
    scale_mma: Any,
    *,
    scale_rows: Any = None,
    activation: str = _PLAIN_SWIGLU_ACTIVATION,
    w13_layout: str = "w13",
    scale_layout: str = "swizzled_128x4",
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    fast_math: bool = True,
    use_pdl: bool = True,
    round_silu: bool = False,
    clamp_after_silu: bool = False,
    sigmoid_div_rn: bool = False,
    live_tokens: Any = None,
    incoming_pdl: bool = False,
    release_dependents: bool = False,
    compiled: Any = None,
    max_m: int | None = None,
    stream: Any = None,
    module: Any = None,
) -> None:
    """Launch one validated fused activation + MXFP8 quantization step.

    ``stream=None`` uses the current CUDA stream; pass a CUDA stream to scope
    the launch to that stream explicitly. ``values``, ``scale_mma``, and
    ``scale_rows`` are the caller-owned MXFP8 dense-row storage bases. When
    ``compiled`` is supplied, its specialization (``emit_act``,
    ``emit_scale_rows``, ``max_m``, intermediate width, activation, layouts,
    ``fast_math``, ``use_pdl``, and device ordinal) must match the launch
    arguments; ``max_m=None`` resolves to the compiled bundle's bound.
    """
    _require_bool("fast_math", fast_math)
    _require_bool("use_pdl", use_pdl)
    _require_bool("round_silu", round_silu)
    _require_bool("clamp_after_silu", clamp_after_silu)
    _require_bool("sigmoid_div_rn", sigmoid_div_rn)
    _require_bool("incoming_pdl", incoming_pdl)
    _require_bool("release_dependents", release_dependents)
    if use_pdl and (incoming_pdl or release_dependents):
        raise ValueError(
            "use_pdl=True cannot be combined with incoming_pdl or release_dependents"
        )
    if type(activation) is not str or activation not in _SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"activation must be one of {_SUPPORTED_ACTIVATIONS}, got {activation!r}"
        )
    if w13_layout not in FUSED_ACT_W13_LAYOUTS:
        raise ValueError(
            f"w13_layout must be one of {FUSED_ACT_W13_LAYOUTS}, got {w13_layout!r}"
        )
    if scale_layout not in FUSED_ACT_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {FUSED_ACT_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    loaded = require_fused_act_module(module)
    features = fused_act_kernel_features(loaded)
    if features is None:
        raise RuntimeError("installed b12x fused-act module disappeared")
    if (round_silu or clamp_after_silu) and not features.round_silu_clamp:
        raise ValueError(
            "installed fused-act kernel does not support round_silu/clamp_after_silu"
        )
    if sigmoid_div_rn and not features.sigmoid_div_rn:
        raise ValueError(
            "installed fused-act kernel does not support sigmoid_div_rn"
        )
    if live_tokens is not None and not features.live_tokens:
        raise ValueError(
            "installed fused-act kernel does not support live_tokens"
        )
    if (incoming_pdl or release_dependents) and not features.independent_pdl:
        raise ValueError(
            "installed fused-act kernel does not support independent PDL flags"
        )
    resolved_max_m = max_m
    if resolved_max_m is not None:
        _require_int("max_m", resolved_max_m, minimum=1, maximum=FUSED_ACT_MAX_M)
    geometry = _tensor_geometry(x)
    if compiled is not None:
        spec = _compiled_bundle_specialization(compiled)
        if spec["emit_act"]:
            raise ValueError(
                "compiled bundle was built with emit_act=True, which this adapter "
                "does not bind (act_out is always None)"
            )
        if spec["emit_scale_rows"] != (scale_rows is not None):
            raise ValueError(
                "scale_rows presence does not match compiled "
                f"emit_scale_rows={spec['emit_scale_rows']}: "
                + (
                    "compiled bundle requires scale_rows"
                    if spec["emit_scale_rows"]
                    else "compiled bundle does not emit scale_rows"
                )
            )
        if max_m is None:
            resolved_max_m = spec["max_m"]
        elif max_m != spec["max_m"]:
            raise ValueError(
                f"max_m={max_m} does not match compiled max_m={spec['max_m']}"
            )
        expected = {
            "activation": activation,
            "w13_layout": w13_layout,
            "scale_layout": scale_layout,
            "fast_math": fast_math,
            "use_pdl": use_pdl,
        }
        mismatched = [name for name, value in expected.items() if spec[name] != value]
        extended_expected = {
            "round_silu": round_silu,
            "clamp_after_silu": clamp_after_silu,
            "sigmoid_div_rn": sigmoid_div_rn,
            "has_live_tokens": live_tokens is not None,
            "incoming_pdl": incoming_pdl,
            "release_dependents": release_dependents,
        }
        for name, value in extended_expected.items():
            if hasattr(compiled, name):
                got = getattr(compiled, name)
                if type(got) is not bool:
                    raise TypeError(
                        f"compiled bundle {name} must be a bool, got {type(got).__name__}"
                    )
                if got != value:
                    mismatched.append(name)
            elif value:
                raise ValueError(
                    f"compiled bundle is missing requested specialization field {name}"
                )
        if mismatched:
            raise ValueError(
                "compiled bundle mode flags do not match launch arguments: "
                + ", ".join(mismatched)
            )
        if geometry is not None:
            rows, width = geometry
            if rows > spec["max_m"]:
                raise ValueError(
                    f"runtime m={rows} exceeds compiled max_m={spec['max_m']}"
                )
            if width % 2 != 0:
                raise ValueError(
                    f"gated activation requires even x width, got {width}"
                )
            intermediate = width // 2
            if intermediate != spec["intermediate_size"]:
                raise ValueError(
                    f"runtime intermediate width {intermediate} does not match "
                    f"compiled intermediate_size={spec['intermediate_size']}"
                )
        device = getattr(x, "device", None)
        if (
            getattr(device, "type", None) == "cuda"
            and getattr(device, "index", None) is not None
            and int(device.index) != spec["device_ordinal"]
        ):
            raise ValueError(
                f"compiled bundle device_ordinal={spec['device_ordinal']} != "
                f"x.device.index={int(device.index)}"
            )
    elif geometry is not None and resolved_max_m is not None:
        if geometry[0] > resolved_max_m:
            raise ValueError(
                f"runtime m={geometry[0]} exceeds max_m={resolved_max_m}"
            )
    launch_kwargs = dict(
        act_out=None,
        scale_rows_out=scale_rows,
        activation=activation,
        w13_layout=w13_layout,
        scale_layout=scale_layout,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        min_amax=0.0,
        fast_math=bool(fast_math),
        use_pdl=bool(use_pdl),
        max_m=resolved_max_m,
        compiled=compiled,
    )
    if features.round_silu_clamp:
        launch_kwargs["round_silu"] = round_silu
        launch_kwargs["clamp_after_silu"] = clamp_after_silu
    if features.sigmoid_div_rn:
        launch_kwargs["sigmoid_div_rn"] = sigmoid_div_rn
    if features.live_tokens:
        launch_kwargs["live_tokens"] = live_tokens
    if features.independent_pdl:
        launch_kwargs["incoming_pdl"] = incoming_pdl
        launch_kwargs["release_dependents"] = release_dependents
    with _stream_scope(stream):
        loaded.launch_fused_act_mxfp8(
            x,
            values,
            scale_mma,
            **launch_kwargs,
        )


def launch_swiglu_mxfp8(
    x: Any,
    values: Any,
    scale_mma: Any,
    *,
    scale_rows: Any = None,
    limit: float = float("inf"),
    round_silu: bool = False,
    clamp_after_silu: bool = False,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    w13_layout: str = "w13",
    scale_layout: str = "swizzled_128x4",
    fast_math: bool = True,
    use_pdl: bool = True,
    sigmoid_div_rn: bool = False,
    live_tokens: Any = None,
    incoming_pdl: bool = False,
    release_dependents: bool = False,
    compiled: Any = None,
    max_m: int | None = None,
    stream: Any = None,
    module: Any = None,
) -> bool:
    """Launch a recipe SwiGLU + MXFP8 quantization step when it has an exact kernel mapping.

    Returns ``False`` without launching when the recipe activation semantics
    have no exact mapping on the installed kernel signature (for example
    ``round_silu`` on the base kernel, unclamped affine SwiGLU, or live-token
    gating on a kernel without ``live_tokens``). Capability, device, alignment,
    shape, and compiled-bundle checks are not covered by the ``False`` return:
    callers that may need the staged fallback must gate through
    :func:`resolve_fused_act_swiglu` or :func:`supports_swiglu_fused_act` before
    calling this helper. Invalid compiled-bundle or launch arguments raise.
    """
    features = fused_act_kernel_features(module)
    use_extended = bool(
        features is not None
        and features.round_silu_clamp
        and (round_silu or clamp_after_silu)
    )
    params = map_swiglu_parameters(
        limit=limit,
        round_silu=round_silu,
        clamp_after_silu=clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        allow_extended=use_extended,
    )
    if params is None:
        return False
    if live_tokens is not None and not (
        features is not None and features.live_tokens
    ):
        return False
    launch_fused_act_mxfp8(
        x,
        values,
        scale_mma,
        scale_rows=scale_rows,
        activation=params.activation,
        w13_layout=w13_layout,
        scale_layout=scale_layout,
        swiglu_limit=params.swiglu_limit,
        swiglu_alpha=params.swiglu_alpha,
        swiglu_beta=params.swiglu_beta,
        round_silu=params.round_silu,
        clamp_after_silu=params.clamp_after_silu,
        fast_math=fast_math,
        use_pdl=use_pdl,
        sigmoid_div_rn=sigmoid_div_rn,
        live_tokens=live_tokens,
        incoming_pdl=incoming_pdl,
        release_dependents=release_dependents,
        compiled=compiled,
        max_m=max_m,
        stream=stream,
        module=module,
    )
    return True


__all__ = [
    "FUSED_ACT_MAX_INTERMEDIATE",
    "FUSED_ACT_MAX_M",
    "FUSED_ACT_MIN_INTERMEDIATE",
    "FUSED_ACT_MODULE",
    "FUSED_ACT_ROUTE_MODULE",
    "FUSED_ACT_SCALE_LAYOUTS",
    "FUSED_ACT_W13_LAYOUTS",
    "FusedActSwiGLUParams",
    "FusedActKernelFeatures",
    "compile_fused_act_bundle",
    "fused_act_available",
    "fused_act_kernel_features",
    "fused_act_pdl_compile_launch_kwargs",
    "fused_act_pdl_enabled",
    "fused_act_pdl_enabled_for_device",
    "fused_act_pdl_kwargs_for_device",
    "fused_act_storage_shapes",
    "fused_act_swiglu_params",
    "launch_fused_act_mxfp8",
    "launch_swiglu_mxfp8",
    "load_fused_act_module",
    "map_swiglu_parameters",
    "public_swiglu_route_available",
    "require_fused_act_module",
    "resolve_fused_act_swiglu",
    "supports_fused_act_mxfp8",
    "supports_swiglu_fused_act",
]

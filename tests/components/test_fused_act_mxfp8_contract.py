# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contract tests for the optional b12x FusedActMxfp8Kernel adapter."""

from __future__ import annotations

from pathlib import Path
import sys
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hyperflare_recipes.components import fused_act_mxfp8 as adapter

DS41_SHARED_INTERMEDIATE = 2304


class _FakeFusedActModule(types.SimpleNamespace):
    def __init__(self, *, device_supported: bool = True, supported: bool = True):
        super().__init__()
        self.calls: list[tuple[str, tuple, dict]] = []
        self.device_supported = device_supported
        self.supported = supported

    def is_supported(self, device=None):
        self.calls.append(("is_supported", (device,), {}))
        return self.device_supported

    def fused_act_mxfp8_supported(self, **kwargs):
        self.calls.append(("fused_act_mxfp8_supported", (), kwargs))
        return self.supported

    def fused_act_mxfp8_scale_shape(self, m, intermediate_size, *, scale_layout="swizzled_128x4"):
        return adapter.fused_act_storage_shapes(
            m, intermediate_size, scale_layout=scale_layout
        )[2]

    def compile_fused_act_mxfp8(self, **kwargs):
        self.calls.append(("compile_fused_act_mxfp8", (), kwargs))
        return types.SimpleNamespace(**kwargs)

    def launch_fused_act_mxfp8(self, *args, **kwargs):
        self.calls.append(("launch_fused_act_mxfp8", args, kwargs))


class FusedActAdapterContractTest(unittest.TestCase):
    def test_optional_module_detection_returns_none_when_import_fails(self):
        with mock.patch.object(adapter.importlib, "import_module", side_effect=ImportError):
            self.assertIsNone(adapter.load_fused_act_module())
            self.assertFalse(
                adapter.supports_fused_act_mxfp8(m=6, intermediate_size=DS41_SHARED_INTERMEDIATE)
            )
        incomplete = types.SimpleNamespace(compile_fused_act_mxfp8=lambda **k: None)
        self.assertIsNone(adapter.load_fused_act_module(incomplete))
        with self.assertRaises(RuntimeError):
            adapter.require_fused_act_module(incomplete)

    def test_map_swiglu_parameters_models_deepseek41_limit_and_fallbacks(self):
        plain = adapter.map_swiglu_parameters(limit=float("inf"))
        self.assertEqual(
            plain,
            adapter.FusedActSwiGLUParams("silu_and_mul", None, None, None),
        )
        self.assertEqual(
            plain.as_kwargs(),
            {
                "activation": "silu_and_mul",
                "swiglu_limit": None,
                "swiglu_alpha": None,
                "swiglu_beta": None,
            },
        )
        limited = adapter.map_swiglu_parameters(limit=10.0)
        self.assertEqual(
            limited,
            adapter.FusedActSwiGLUParams("swigluoai", 10.0, 1.0, 0.0),
        )
        self.assertEqual(
            adapter.map_swiglu_parameters(limit=4.0, swiglu_alpha=1.5, swiglu_beta=0.5),
            adapter.FusedActSwiGLUParams("swigluoai", 4.0, 1.5, 0.5),
        )
        # The pinned kernel has no round_silu, clamp_after_silu, or unclamped affine SwiGLU.
        self.assertIsNone(adapter.map_swiglu_parameters(limit=10.0, round_silu=True))
        self.assertIsNone(adapter.map_swiglu_parameters(limit=10.0, clamp_after_silu=True))
        self.assertIsNone(adapter.map_swiglu_parameters(limit=float("inf"), swiglu_alpha=1.5))
        self.assertIsNone(adapter.map_swiglu_parameters(limit=float("inf"), swiglu_beta=0.5))
        with self.assertRaises(TypeError):
            adapter.map_swiglu_parameters(limit=10.0, round_silu=1)
        with self.assertRaises(TypeError):
            adapter.map_swiglu_parameters(limit=10.0, clamp_after_silu=1)
        for bad in (0.0, -1.0, float("nan"), float("-inf")):
            with self.assertRaises(ValueError):
                adapter.map_swiglu_parameters(limit=bad)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                adapter.map_swiglu_parameters(limit=10.0, swiglu_alpha=bad)
            with self.assertRaises(ValueError):
                adapter.map_swiglu_parameters(limit=10.0, swiglu_beta=bad)
        with self.assertRaises(TypeError):
            adapter.map_swiglu_parameters(limit=True)
        self.assertIsNone(
            adapter.map_swiglu_parameters(limit=10.0, round_silu=True),
            "unsupported rounding must fall back even when the limit is representable",
        )

    def test_storage_shapes_match_mxfp8_dense_rows_and_swizzled_k_tiles(self):
        values, rows, mma = adapter.fused_act_storage_shapes(1, DS41_SHARED_INTERMEDIATE)
        self.assertEqual(values, (1, 2304))
        self.assertEqual(rows, (1, 1, 72))
        # 2304 / 32 = 72 MC groups -> 18 k tiles of 4 groups.
        self.assertEqual(mma, (1, 1, 18, 32, 4, 4))
        self.assertEqual(adapter.fused_act_storage_shapes(128, 2304)[2], (1, 1, 18, 32, 4, 4))
        self.assertEqual(adapter.fused_act_storage_shapes(129, 2304)[2], (1, 2, 18, 32, 4, 4))
        self.assertEqual(adapter.fused_act_storage_shapes(129, 2304)[1], (1, 129, 72))
        self.assertEqual(adapter.fused_act_storage_shapes(0, 64)[2], (1, 0, 1, 32, 4, 4))
        self.assertEqual(
            adapter.fused_act_storage_shapes(6, 2304, scale_layout="linear"),
            ((6, 2304), (1, 6, 72), (6, 72)),
        )
        with self.assertRaises(ValueError):
            adapter.fused_act_storage_shapes(-1, 2304)
        with self.assertRaises(ValueError):
            adapter.fused_act_storage_shapes(1, 96)
        with self.assertRaises(ValueError):
            adapter.fused_act_storage_shapes(1, 32832)
        with self.assertRaises(ValueError):
            adapter.fused_act_storage_shapes(1, 2304, scale_layout="linear_v2")

    def test_supports_and_swiglu_gate_use_capability_and_semantics(self):
        fake = _FakeFusedActModule()
        self.assertTrue(
            adapter.supports_fused_act_mxfp8(
                m=6, intermediate_size=2304, device="cuda:0", module=fake
            )
        )
        self.assertIn(("is_supported", ("cuda:0",), {}), fake.calls)
        self.assertTrue(
            adapter.supports_swiglu_fused_act(
                m=6,
                intermediate_size=2304,
                device="cuda:0",
                limit=10.0,
                module=fake,
            )
        )
        self.assertTrue(
            adapter.supports_swiglu_fused_act(
                m=6,
                intermediate_size=2304,
                device="cuda:0",
                limit=float("inf"),
                module=fake,
            )
        )
        calls_before = len(fake.calls)
        self.assertFalse(
            adapter.supports_swiglu_fused_act(
                m=6,
                intermediate_size=2304,
                device="cuda:0",
                limit=10.0,
                round_silu=True,
                module=fake,
            )
        )
        self.assertFalse(
            adapter.supports_swiglu_fused_act(
                m=6,
                intermediate_size=2304,
                device="cuda:0",
                limit=10.0,
                clamp_after_silu=True,
                module=fake,
            )
        )
        self.assertEqual(len(fake.calls), calls_before, "fallback semantics must not query the kernel")

        unsupported_device = _FakeFusedActModule(device_supported=False)
        self.assertFalse(
            adapter.supports_fused_act_mxfp8(
                m=6, intermediate_size=2304, device="cuda:0", module=unsupported_device
            )
        )
        unsupported_shape = _FakeFusedActModule(supported=False)
        self.assertFalse(
            adapter.supports_fused_act_mxfp8(
                m=6, intermediate_size=2304, device="cuda:0", module=unsupported_shape
            )
        )
        self.assertFalse(
            adapter.supports_fused_act_mxfp8(
                m=True, intermediate_size=2304, device="cuda:0", module=_FakeFusedActModule()
            )
        )
        self.assertFalse(
            adapter.supports_fused_act_mxfp8(
                m=6, intermediate_size=2304, device="cuda:0", w13_layout="bad", module=fake
            )
        )

    def test_compile_defaults_and_launch_delegate_exact_swiglu_contract(self):
        fake = _FakeFusedActModule()
        bundle = adapter.compile_fused_act_bundle(
            device_ordinal=0,
            max_m=256,
            intermediate_size=2304,
            activation="swigluoai",
            module=fake,
        )
        self.assertEqual(
            vars(bundle),
            {
                "max_m": 256,
                "intermediate_size": 2304,
                "activation": "swigluoai",
                "w13_layout": "w13",
                "scale_layout": "swizzled_128x4",
                "emit_act": False,
                "emit_scale_rows": True,
                "fast_math": True,
                "use_pdl": True,
                "device_ordinal": 0,
            },
        )
        x = types.SimpleNamespace(shape=(6, 4608))
        values, scale_mma, scale_rows = object(), object(), object()
        launched = adapter.launch_swiglu_mxfp8(
            x,
            values,
            scale_mma,
            scale_rows=scale_rows,
            limit=10.0,
            compiled=bundle,
            module=fake,
        )
        self.assertTrue(launched)
        name, args, kwargs = fake.calls[-1]
        self.assertEqual(name, "launch_fused_act_mxfp8")
        self.assertEqual(args, (x, values, scale_mma))
        self.assertEqual(
            kwargs,
            {
                "act_out": None,
                "scale_rows_out": scale_rows,
                "activation": "swigluoai",
                "w13_layout": "w13",
                "scale_layout": "swizzled_128x4",
                "swiglu_limit": 10.0,
                "swiglu_alpha": 1.0,
                "swiglu_beta": 0.0,
                "min_amax": 0.0,
                "fast_math": True,
                "use_pdl": True,
                "max_m": 256,
                "compiled": bundle,
            },
        )
        calls_before = len(fake.calls)
        self.assertFalse(
            adapter.launch_swiglu_mxfp8(
                x,
                values,
                scale_mma,
                limit=10.0,
                round_silu=True,
                module=fake,
            )
        )
        self.assertEqual(len(fake.calls), calls_before)

    def test_compiled_bundle_contract_rejects_mismatched_specializations(self):
        fake = _FakeFusedActModule()
        bundle = adapter.compile_fused_act_bundle(
            device_ordinal=0,
            max_m=256,
            intermediate_size=2304,
            activation="swigluoai",
            module=fake,
        )
        x = types.SimpleNamespace(shape=(6, 4608))
        values, scale_mma, scale_rows = object(), object(), object()

        # compile defaults emit_scale_rows=True, so a launch without scale_rows mismatches.
        with self.assertRaisesRegex(ValueError, "compiled bundle requires scale_rows"):
            adapter.launch_swiglu_mxfp8(
                x, values, scale_mma, limit=10.0, compiled=bundle, module=fake
            )
        with self.assertRaisesRegex(ValueError, "does not match compiled max_m"):
            adapter.launch_swiglu_mxfp8(
                x,
                values,
                scale_mma,
                scale_rows=scale_rows,
                limit=10.0,
                compiled=bundle,
                max_m=128,
                module=fake,
            )
        with self.assertRaisesRegex(ValueError, "do not match launch arguments: activation"):
            adapter.launch_swiglu_mxfp8(
                x,
                values,
                scale_mma,
                scale_rows=scale_rows,
                limit=float("inf"),
                compiled=bundle,
                module=fake,
            )
        with self.assertRaisesRegex(ValueError, "exceeds compiled max_m"):
            adapter.launch_swiglu_mxfp8(
                types.SimpleNamespace(shape=(257, 4608)),
                values,
                scale_mma,
                scale_rows=scale_rows,
                limit=10.0,
                compiled=bundle,
                module=fake,
            )
        with self.assertRaisesRegex(ValueError, "does not match compiled intermediate_size"):
            adapter.launch_swiglu_mxfp8(
                types.SimpleNamespace(shape=(6, 4606)),
                values,
                scale_mma,
                scale_rows=scale_rows,
                limit=10.0,
                compiled=bundle,
                module=fake,
            )
        with self.assertRaisesRegex(ValueError, "emit_act=True"):
            adapter.compile_fused_act_bundle(
                device_ordinal=0,
                max_m=16,
                intermediate_size=2304,
                emit_act=True,
                module=fake,
            )
        no_rows = adapter.compile_fused_act_bundle(
            device_ordinal=0,
            max_m=16,
            intermediate_size=2304,
            emit_scale_rows=False,
            module=fake,
        )
        with self.assertRaisesRegex(ValueError, "compiled bundle does not emit scale_rows"):
            adapter.launch_swiglu_mxfp8(
                types.SimpleNamespace(shape=(6, 4608)),
                values,
                scale_mma,
                scale_rows=scale_rows,
                compiled=no_rows,
                module=fake,
            )
        self.assertTrue(
            adapter.launch_swiglu_mxfp8(
                types.SimpleNamespace(shape=(6, 4608)),
                values,
                scale_mma,
                compiled=no_rows,
                module=fake,
            )
        )
        self.assertIsNone(fake.calls[-1][2]["scale_rows_out"])
        with self.assertRaisesRegex(TypeError, "missing attributes"):
            adapter.launch_fused_act_mxfp8(
                x, values, scale_mma, scale_rows=scale_rows, compiled={}, module=fake
            )

    def test_available_and_pure_swiglu_shape_resolution_gate(self):
        with mock.patch.object(adapter.importlib, "import_module", side_effect=ImportError):
            self.assertFalse(adapter.fused_act_available())
        fake = _FakeFusedActModule()
        self.assertTrue(adapter.fused_act_available(fake))
        self.assertIsNone(
            adapter.fused_act_swiglu_params(
                rows=0, width=2304, limit=10.0
            )
        )
        self.assertIsNone(
            adapter.fused_act_swiglu_params(rows=6, width=2304, padded_k=2368, limit=10.0)
        )
        self.assertIsNone(
            adapter.fused_act_swiglu_params(rows=6, width=2304, limit=10.0, round_silu=True)
        )
        self.assertIsNone(
            adapter.fused_act_swiglu_params(rows=6, width=2304, limit=10.0, clamp_after_silu=True)
        )
        self.assertEqual(
            adapter.fused_act_swiglu_params(rows=6, width=2304, padded_k=2304, limit=10.0),
            adapter.FusedActSwiGLUParams("swigluoai", 10.0, 1.0, 0.0),
        )
        self.assertEqual(
            adapter.fused_act_swiglu_params(rows=6, width=2304, limit=float("inf")),
            adapter.FusedActSwiGLUParams("silu_and_mul", None, None, None),
        )
        self.assertEqual(
            adapter.resolve_fused_act_swiglu(
                rows=6, width=2304, device="cuda:0", limit=10.0, module=fake
            ),
            adapter.FusedActSwiGLUParams("swigluoai", 10.0, 1.0, 0.0),
        )
        self.assertIsNone(
            adapter.resolve_fused_act_swiglu(
                rows=6, width=2304, device="cuda:0", limit=10.0, round_silu=True, module=fake
            )
        )

if __name__ == "__main__":
    unittest.main()

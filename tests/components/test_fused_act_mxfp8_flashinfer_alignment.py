# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contract tests for FusedAct kernel ABI feature detection."""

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

INTERMEDIATE = 2304


class _BaseBundle(types.SimpleNamespace):
    pass


class _ExtendedBundle(types.SimpleNamespace):
    pass


class _BaseKernelModule(types.SimpleNamespace):
    """Fake matching the base b12x kernel signatures without extended options."""

    def __init__(self, *, supported: bool = True):
        super().__init__()
        self.calls: list[tuple[str, tuple, dict]] = []
        self.supported = supported

    def is_supported(self, device=None):
        return True

    def fused_act_mxfp8_supported(
        self,
        *,
        m,
        intermediate_size,
        activation="silu_and_mul",
        w13_layout="w13",
        scale_layout="swizzled_128x4",
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
    ):
        self.calls.append(
            (
                "fused_act_mxfp8_supported",
                (m, intermediate_size, activation),
                {},
            )
        )
        return self.supported

    def fused_act_mxfp8_scale_shape(
        self, m, intermediate_size, *, scale_layout="swizzled_128x4"
    ):
        return adapter.fused_act_storage_shapes(
            m, intermediate_size, scale_layout=scale_layout
        )[2]

    def compile_fused_act_mxfp8(
        self,
        *,
        max_m,
        intermediate_size,
        activation="silu_and_mul",
        w13_layout="w13",
        scale_layout="swizzled_128x4",
        emit_act=False,
        emit_scale_rows=False,
        fast_math=False,
        use_pdl=True,
        device_ordinal=None,
    ):
        kwargs = dict(
            max_m=max_m,
            intermediate_size=intermediate_size,
            activation=activation,
            w13_layout=w13_layout,
            scale_layout=scale_layout,
            emit_act=emit_act,
            emit_scale_rows=emit_scale_rows,
            fast_math=fast_math,
            use_pdl=use_pdl,
            device_ordinal=device_ordinal,
        )
        self.calls.append(("compile_fused_act_mxfp8", (), kwargs))
        return _BaseBundle(**kwargs)

    def launch_fused_act_mxfp8(
        self,
        x,
        q_out,
        scale_out,
        *,
        act_out=None,
        scale_rows_out=None,
        activation="silu_and_mul",
        w13_layout="w13",
        scale_layout="swizzled_128x4",
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        min_amax=0.0,
        fast_math=False,
        use_pdl=True,
        max_m=None,
        compiled=None,
    ):
        self.calls.append(
            (
                "launch_fused_act_mxfp8",
                (x, q_out, scale_out),
                dict(
                    act_out=act_out,
                    scale_rows_out=scale_rows_out,
                    activation=activation,
                    w13_layout=w13_layout,
                    scale_layout=scale_layout,
                    swiglu_limit=swiglu_limit,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_beta=swiglu_beta,
                    min_amax=min_amax,
                    fast_math=fast_math,
                    use_pdl=use_pdl,
                    max_m=max_m,
                    compiled=compiled,
                ),
            )
        )


class _ExtendedKernelModule(_BaseKernelModule):
    """Fake matching the flashinfer-lil #113 extended kernel signatures."""

    def fused_act_mxfp8_supported(
        self,
        *,
        m,
        intermediate_size,
        activation="silu_and_mul",
        w13_layout="w13",
        scale_layout="swizzled_128x4",
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        round_silu=False,
        clamp_after_silu=False,
    ):
        return self.supported and not (
            (round_silu or clamp_after_silu) and activation != "swigluoai"
        )

    def compile_fused_act_mxfp8(
        self,
        *,
        max_m,
        intermediate_size,
        activation="silu_and_mul",
        w13_layout="w13",
        scale_layout="swizzled_128x4",
        emit_act=False,
        emit_scale_rows=False,
        fast_math=False,
        use_pdl=True,
        round_silu=False,
        clamp_after_silu=False,
        sigmoid_div_rn=True,
        has_live_tokens=False,
        incoming_pdl=False,
        release_dependents=False,
        device_ordinal=None,
    ):
        kwargs = dict(
            max_m=max_m,
            intermediate_size=intermediate_size,
            activation=activation,
            w13_layout=w13_layout,
            scale_layout=scale_layout,
            emit_act=emit_act,
            emit_scale_rows=emit_scale_rows,
            fast_math=fast_math,
            use_pdl=use_pdl,
            round_silu=round_silu,
            clamp_after_silu=clamp_after_silu,
            sigmoid_div_rn=sigmoid_div_rn,
            has_live_tokens=has_live_tokens,
            incoming_pdl=incoming_pdl,
            release_dependents=release_dependents,
            device_ordinal=device_ordinal,
        )
        self.calls.append(("compile_fused_act_mxfp8", (), kwargs))
        return _ExtendedBundle(**kwargs)

    def launch_fused_act_mxfp8(
        self,
        x,
        q_out,
        scale_out,
        *,
        act_out=None,
        scale_rows_out=None,
        activation="silu_and_mul",
        w13_layout="w13",
        scale_layout="swizzled_128x4",
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        min_amax=0.0,
        fast_math=False,
        use_pdl=True,
        round_silu=False,
        clamp_after_silu=False,
        sigmoid_div_rn=True,
        live_tokens=None,
        incoming_pdl=False,
        release_dependents=False,
        max_m=None,
        compiled=None,
    ):
        self.calls.append(
            (
                "launch_fused_act_mxfp8",
                (x, q_out, scale_out),
                dict(
                    act_out=act_out,
                    scale_rows_out=scale_rows_out,
                    activation=activation,
                    w13_layout=w13_layout,
                    scale_layout=scale_layout,
                    swiglu_limit=swiglu_limit,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_beta=swiglu_beta,
                    min_amax=min_amax,
                    fast_math=fast_math,
                    use_pdl=use_pdl,
                    round_silu=round_silu,
                    clamp_after_silu=clamp_after_silu,
                    sigmoid_div_rn=sigmoid_div_rn,
                    live_tokens=live_tokens,
                    incoming_pdl=incoming_pdl,
                    release_dependents=release_dependents,
                    max_m=max_m,
                    compiled=compiled,
                ),
            )
        )


class FusedActFlashinferAlignmentTest(unittest.TestCase):
    def test_feature_detection_distinguishes_base_and_extended_kernels(self):
        base = adapter.fused_act_kernel_features(_BaseKernelModule())
        self.assertIsNotNone(base)
        self.assertFalse(base.round_silu_clamp)
        self.assertFalse(base.sigmoid_div_rn)
        self.assertFalse(base.live_tokens)
        self.assertFalse(base.independent_pdl)
        self.assertFalse(base.extended)
        with mock.patch.object(
            adapter.importlib, "import_module", side_effect=ImportError
        ):
            self.assertFalse(adapter.public_swiglu_route_available())
        extended = adapter.fused_act_kernel_features(_ExtendedKernelModule())
        self.assertTrue(extended.round_silu_clamp)
        self.assertTrue(extended.sigmoid_div_rn)
        self.assertTrue(extended.live_tokens)
        self.assertTrue(extended.independent_pdl)
        self.assertTrue(extended.extended)

    def test_public_route_detection_requires_both_route_helpers(self):
        route = types.SimpleNamespace(
            _swiglu_mxfp8_fused_act_route_eligible=lambda **kwargs: True,
            _get_fused_act_swiglu_mxfp8_rows_quant=lambda **kwargs: None,
        )
        with mock.patch.object(
            adapter.importlib, "import_module", return_value=route
        ):
            self.assertTrue(adapter.public_swiglu_route_available())
        incomplete = types.SimpleNamespace(
            _swiglu_mxfp8_fused_act_route_eligible=lambda **kwargs: True
        )
        with mock.patch.object(
            adapter.importlib, "import_module", return_value=incomplete
        ):
            self.assertFalse(adapter.public_swiglu_route_available())

    def test_extended_swiglu_mapping_is_opt_in_and_requires_clamped_limit(self):
        self.assertIsNone(
            adapter.map_swiglu_parameters(limit=10.0, round_silu=True)
        )
        params = adapter.map_swiglu_parameters(
            limit=10.0, round_silu=True, allow_extended=True
        )
        self.assertEqual(
            params,
            adapter.FusedActSwiGLUParams(
                "swigluoai", 10.0, 1.0, 0.0, round_silu=True
            ),
        )
        self.assertEqual(params.as_kwargs()["round_silu"], True)
        self.assertNotIn("clamp_after_silu", params.as_kwargs())
        clamped = adapter.map_swiglu_parameters(
            limit=10.0, clamp_after_silu=True, allow_extended=True
        )
        self.assertTrue(clamped.clamp_after_silu)
        self.assertEqual(clamped.as_kwargs()["clamp_after_silu"], True)
        self.assertIsNone(
            adapter.map_swiglu_parameters(
                limit=float("inf"), round_silu=True, allow_extended=True
            )
        )
        with self.assertRaises(TypeError):
            adapter.map_swiglu_parameters(
                limit=10.0, round_silu=True, allow_extended=1
            )

    def test_support_resolution_gates_extended_semantics_and_live_tokens(self):
        base = _BaseKernelModule()
        self.assertFalse(
            adapter.supports_swiglu_fused_act(
                m=6,
                intermediate_size=INTERMEDIATE,
                device="cuda:0",
                limit=10.0,
                round_silu=True,
                module=base,
            )
        )
        self.assertFalse(
            adapter.supports_swiglu_fused_act(
                m=6,
                intermediate_size=INTERMEDIATE,
                device="cuda:0",
                limit=10.0,
                live_tokens_gating=True,
                module=base,
            )
        )
        extended = _ExtendedKernelModule()
        self.assertTrue(
            adapter.supports_swiglu_fused_act(
                m=6,
                intermediate_size=INTERMEDIATE,
                device="cuda:0",
                limit=10.0,
                round_silu=True,
                live_tokens_gating=True,
                module=extended,
            )
        )
        params = adapter.resolve_fused_act_swiglu(
            rows=6,
            width=INTERMEDIATE,
            device="cuda:0",
            limit=10.0,
            clamp_after_silu=True,
            live_tokens_gating=True,
            module=extended,
        )
        self.assertIsNotNone(params)
        self.assertTrue(params.clamp_after_silu)
        self.assertIsNone(
            adapter.resolve_fused_act_swiglu(
                rows=6,
                width=INTERMEDIATE,
                device="cuda:0",
                limit=10.0,
                round_silu=True,
                module=base,
            )
        )

    def test_extended_compile_and_launch_forward_new_keywords_only_when_supported(self):
        x = types.SimpleNamespace(shape=(6, 2 * INTERMEDIATE))
        values, scale_mma, scale_rows = object(), object(), object()
        live = object()

        base = _BaseKernelModule()
        base_bundle = adapter.compile_fused_act_bundle(
            device_ordinal=0,
            max_m=6,
            intermediate_size=INTERMEDIATE,
            activation="swigluoai",
            module=base,
        )
        base_compile = base.calls[-1][2]
        self.assertNotIn("round_silu", base_compile)
        self.assertNotIn("sigmoid_div_rn", base_compile)
        self.assertNotIn("has_live_tokens", base_compile)
        with self.assertRaisesRegex(ValueError, "live_tokens"):
            adapter.launch_fused_act_mxfp8(
                x,
                values,
                scale_mma,
                scale_rows=scale_rows,
                activation="swigluoai",
                live_tokens=live,
                compiled=base_bundle,
                module=base,
            )
        adapter.launch_fused_act_mxfp8(
            x,
            values,
            scale_mma,
            scale_rows=scale_rows,
            activation="swigluoai",
            compiled=base_bundle,
            module=base,
        )
        self.assertNotIn("sigmoid_div_rn", base.calls[-1][2])

        extended = _ExtendedKernelModule()
        bundle = adapter.compile_fused_act_bundle(
            device_ordinal=0,
            max_m=6,
            intermediate_size=INTERMEDIATE,
            activation="swigluoai",
            round_silu=True,
            has_live_tokens=True,
            module=extended,
        )
        compile_kwargs = extended.calls[-1][2]
        self.assertTrue(compile_kwargs["round_silu"])
        self.assertFalse(compile_kwargs["clamp_after_silu"])
        self.assertFalse(compile_kwargs["sigmoid_div_rn"])
        self.assertTrue(compile_kwargs["has_live_tokens"])
        self.assertFalse(compile_kwargs["incoming_pdl"])
        self.assertFalse(compile_kwargs["release_dependents"])
        launched = adapter.launch_swiglu_mxfp8(
            x,
            values,
            scale_mma,
            scale_rows=scale_rows,
            limit=10.0,
            round_silu=True,
            live_tokens=live,
            compiled=bundle,
            module=extended,
        )
        self.assertTrue(launched)
        launch_kwargs = extended.calls[-1][2]
        self.assertTrue(launch_kwargs["round_silu"])
        self.assertFalse(launch_kwargs["clamp_after_silu"])
        self.assertFalse(launch_kwargs["sigmoid_div_rn"])
        self.assertIs(launch_kwargs["live_tokens"], live)
        self.assertFalse(launch_kwargs["incoming_pdl"])
        self.assertFalse(launch_kwargs["release_dependents"])

    def test_extended_compiled_bundle_mismatch_and_pdl_exclusion_raise(self):
        extended = _ExtendedKernelModule()
        bundle = adapter.compile_fused_act_bundle(
            device_ordinal=0,
            max_m=6,
            intermediate_size=INTERMEDIATE,
            activation="swigluoai",
            module=extended,
        )
        x = types.SimpleNamespace(shape=(6, 2 * INTERMEDIATE))
        values, scale_mma, scale_rows = object(), object(), object()
        with self.assertRaisesRegex(ValueError, "mode flags do not match"):
            adapter.launch_fused_act_mxfp8(
                x,
                values,
                scale_mma,
                scale_rows=scale_rows,
                activation="swigluoai",
                round_silu=True,
                compiled=bundle,
                module=extended,
            )
        with self.assertRaisesRegex(ValueError, "use_pdl=True"):
            adapter.compile_fused_act_bundle(
                device_ordinal=0,
                max_m=6,
                intermediate_size=INTERMEDIATE,
                use_pdl=True,
                incoming_pdl=True,
                module=extended,
            )
        with self.assertRaisesRegex(ValueError, "use_pdl=True"):
            adapter.launch_fused_act_mxfp8(
                x,
                values,
                scale_mma,
                scale_rows=scale_rows,
                activation="swigluoai",
                use_pdl=True,
                release_dependents=True,
                compiled=bundle,
                module=extended,
            )


if __name__ == "__main__":
    unittest.main()

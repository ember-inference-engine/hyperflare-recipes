# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``--dp-ep-verify-tbo`` odd-strip prequant & roofline planner."""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import sys
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_planner_module():
    path = ROOT / "hyperflare_recipes/recipes/deepseek41/verify_tbo_planner.py"
    spec = importlib.util.spec_from_file_location("verify_tbo_planner", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_tbo_planner"] = mod
    spec.loader.exec_module(mod)
    return mod


_PLANNER = _load_planner_module()
VerifyTboHardwareProfile = _PLANNER.VerifyTboHardwareProfile
estimate_verify_tbo_layer = _PLANNER.estimate_verify_tbo_layer
recommend_verify_tbo_params = _PLANNER.recommend_verify_tbo_params
route_payload_bytes = _PLANNER.route_payload_bytes


def _infer_shape(data) -> tuple[int, ...]:
    if not isinstance(data, list):
        return ()
    if not data:
        return (0,)
    return (len(data),) + _infer_shape(data[0])


def _fill_shape(shape: tuple[int, ...], value: float):
    if not shape:
        return value
    return [_fill_shape(shape[1:], value) for _ in range(shape[0])]


class _FakeTensor:
    def __init__(self, rows, *, dtype: str = "uint8", view_log: list[str] | None = None):
        self.rows = rows
        self.dtype = dtype
        self.view_log = view_log if view_log is not None else []
        self._shape = _infer_shape(rows)
        self.ndim = len(self._shape)

    def __getitem__(self, sl):
        return _FakeTensor(self.rows[sl], dtype=self.dtype, view_log=self.view_log)

    def view(self, new_dtype: str) -> "_FakeTensor":
        self.view_log.append(f"{self.dtype}->{new_dtype}")
        return _FakeTensor(self.rows, dtype=new_dtype, view_log=self.view_log)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape


def _fake_pad(tensor: _FakeTensor, pad_spec: tuple[int, ...], value: float = 0.0) -> _FakeTensor:
    # Enforce TorchInductor safety: FP8/UE8M0 tensors must be viewed as uint8 before F.pad!
    assert tensor.dtype == "uint8" or tensor.dtype == "bfloat16" or tensor.dtype == "int32", (
        f"unexpected dtype {tensor.dtype} passed directly to F.pad"
    )
    assert len(pad_spec) == 2 * tensor.ndim, f"pad_spec {pad_spec} mismatch for ndim={tensor.ndim}"
    assert all(x == 0 for x in pad_spec[:-1]), f"expected dim-0 tail pad only, got {pad_spec}"
    pad_b = pad_spec[-1]
    tail = [_fill_shape(tensor.shape[1:], value) for _ in range(pad_b)]
    return _FakeTensor(list(tensor.rows) + tail, dtype=tensor.dtype, view_log=tensor.view_log)


def _load_decoder_methods(*names: str, extra_globals: dict):
    decoder_path = ROOT / "hyperflare_recipes/recipes/deepseek41/decoder.py"
    src = decoder_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(decoder_path))
    wanted = set(names)
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in wanted and node.name not in found:
            found[node.name] = node
    missing = wanted - set(found)
    assert not missing, f"missing methods in decoder.py: {missing}"
    mod_ast = ast.Module(body=[found[n] for n in names], type_ignores=[])
    ns = dict(extra_globals)
    exec(compile(mod_ast, str(decoder_path), "exec"), ns)
    return ns


class VerifyTboPlannerTest(unittest.TestCase):
    def _make_fake_torch(self):
        return types.SimpleNamespace(
            int32="int32",
            uint8="uint8",
            bfloat16="bfloat16",
            float8_e4m3fn="float8_e4m3fn",
            float8_e8m0fnu="float8_e8m0fnu",
            Tensor=_FakeTensor,
            nn=types.SimpleNamespace(functional=types.SimpleNamespace(pad=_fake_pad)),
            ops=types.SimpleNamespace(flare=types.SimpleNamespace(snapshot=lambda x: x)),
            cat=lambda items, dim=0: _FakeTensor(
                [r for t in items for r in t.rows], dtype=items[0].dtype
            ),
        )

    def test_odd_strip_prequant_preserved_across_all_three_multi_strip_paths(self) -> None:
        fake_torch = self._make_fake_torch()
        ns = _load_decoder_methods(
            "_slice_dp_ep_tbo_strip",
            "_slice_dp_ep_prequant_kwargs",
            "_run_dp_ep_ffn",
            "_run_dp_ep_ffn_tbo_dual_channel",
            "_run_dp_ep_ffn_tbo",
            extra_globals={"torch": fake_torch},
        )

        dispatched_prequant: list[tuple[str, tuple[int, ...], tuple[int, ...], list, list, str, str]] = []

        class _RecordingEp:
            supports_async_combine = True
            supports_deferred_combine_addend = False

            def __init__(self, label: str):
                self.label = label
                self._token = f"tok:{label}"

            def start_dispatch(
                self,
                vals,
                ids,
                weights,
                *,
                live_local=None,
                dependencies=(),
                prequant_values=None,
                prequant_scales=None,
            ):
                assert prequant_values is not None, f"{self.label} dropped prequant_values on odd strip!"
                assert prequant_scales is not None, f"{self.label} dropped prequant_scales on odd strip!"
                dispatched_prequant.append(
                    (
                        self.label,
                        prequant_values.shape,
                        prequant_scales.shape,
                        list(prequant_values.rows[-1]),
                        list(prequant_scales.rows[-1]),
                        prequant_values.dtype,
                        prequant_scales.dtype,
                    )
                )
                return (vals, ids, weights)

            def finish_dispatch(self, pending, *, dependencies=()):
                vals, ids, weights = pending
                return vals, None, ids, weights

            def combine(self, ep_out, *, addend=None, live_local=None):
                return _FakeTensor(
                    [[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(ep_out.rows, addend.rows)],
                    dtype="bfloat16",
                )

            def start_combine(self, ep_out, *, addend=None, live_local=None, dependencies=()):
                return (ep_out, addend)

            def finish_combine(self, pending, *, addend=None, dependencies=()):
                ep_out, saved_addend = pending
                add = saved_addend if addend is None else addend
                return _FakeTensor(
                    [[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(ep_out.rows, add.rows)],
                    dtype="bfloat16",
                )

        layer = types.SimpleNamespace(
            ep_num_strips=2,
            ep_strip_tokens=4,
            ep_tail_live=3,
            ep_a2a=_RecordingEp("ch0"),
            ep_a2a_alt=_RecordingEp("ch1"),
            router_projection=lambda x, **kw: x,
            router=lambda x, **kw: types.SimpleNamespace(ids=x, weights=x),
            shared=lambda x, **kw: x,
            experts=lambda v, i, w, a_scales=None, **kw: v,
        )
        for m in (
            "_slice_dp_ep_tbo_strip",
            "_slice_dp_ep_prequant_kwargs",
            "_run_dp_ep_ffn",
            "_run_dp_ep_ffn_tbo_dual_channel",
            "_run_dp_ep_ffn_tbo",
        ):
            setattr(layer, m, types.MethodType(ns[m], layer))

        # Odd T=7 -> strip 0 (4 rows) + strip 1 (3 live + 1 padded row);
        # use FP8 / UE8M0 dtypes to prove uint8 view round-trip around F.pad!
        norm = _FakeTensor([[float(r + 1), float(r + 2)] for r in range(7)], dtype="bfloat16")
        ids = _FakeTensor([[r, r + 1] for r in range(7)], dtype="int32")
        weights = _FakeTensor([[0.5, 0.5] for _ in range(7)], dtype="bfloat16")
        val_views: list[str] = []
        scale_views: list[str] = []
        pq_vals = _FakeTensor(
            [[r * 10 + 1, r * 10 + 2] for r in range(7)],
            dtype="float8_e4m3fn",
            view_log=val_views,
        )
        pq_scales = _FakeTensor(
            [[120 + r] for r in range(7)],
            dtype="float8_e8m0fnu",
            view_log=scale_views,
        )

        # 1. Dual-channel TBO
        out_dual = layer._run_dp_ep_ffn_tbo(norm, ep_prequant=(pq_vals, pq_scales))
        self.assertEqual(out_dual.shape, (7, 2))
        self.assertEqual(len(dispatched_prequant), 2)
        self.assertEqual(
            dispatched_prequant[0],
            ("ch0", (4, 2), (4, 1), [31, 32], [123], "float8_e4m3fn", "float8_e8m0fnu"),
        )
        self.assertEqual(
            dispatched_prequant[1],
            ("ch1", (4, 2), (4, 1), [0, 0], [127], "float8_e4m3fn", "float8_e8m0fnu"),
        )
        self.assertEqual(val_views, ["float8_e4m3fn->uint8", "uint8->float8_e4m3fn"])
        self.assertEqual(scale_views, ["float8_e8m0fnu->uint8", "uint8->float8_e8m0fnu"])

        # 2. Single-channel TBO
        dispatched_prequant.clear()
        layer.ep_a2a_alt = None
        out_single_tbo = layer._run_dp_ep_ffn_tbo(norm, ep_prequant=(pq_vals, pq_scales))
        self.assertEqual(out_single_tbo.shape, (7, 2))
        self.assertEqual(len(dispatched_prequant), 2)
        self.assertEqual(dispatched_prequant[1][3], [0, 0])
        self.assertEqual(dispatched_prequant[1][4], [127])

        # 3. Non-TBO multi-strip _run_dp_ep_ffn (Blocker 2 parity)
        dispatched_prequant.clear()
        out_non_tbo = layer._run_dp_ep_ffn(norm, ids, weights, ep_prequant=(pq_vals, pq_scales))
        self.assertEqual(out_non_tbo.shape, (7, 2))
        self.assertEqual(len(dispatched_prequant), 2)
        self.assertEqual(dispatched_prequant[1][3], [0, 0])
        self.assertEqual(dispatched_prequant[1][4], [127])

        # 4. Dynamic 3D tensor pads dim 0 cleanly & out-of-bounds fails closed!
        t3d_v = _FakeTensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype="uint8")
        t3d_s = _FakeTensor([[[127]], [[127]]], dtype="uint8")
        res_3d = layer._slice_dp_ep_prequant_kwargs((t3d_v, t3d_s), 0, 2, 4)
        self.assertEqual(res_3d["prequant_values"].shape, (4, 2, 2))
        self.assertEqual(res_3d["prequant_scales"].shape, (4, 1, 1))
        self.assertEqual(res_3d["prequant_values"].rows[3], [[0, 0], [0, 0]])
        self.assertEqual(res_3d["prequant_scales"].rows[3], [[127]])
        with self.assertRaises(ValueError):
            layer._slice_dp_ep_prequant_kwargs((t3d_v, t3d_s), 0, 3, 4)

    def test_roofline_planner_uses_real_dsv41_mxfp8_geometry_and_optional_bf16(self) -> None:
        hw = VerifyTboHardwareProfile()
        # Blocker 1 regression: real DeepSeek-V4.1-Flash geometry (5120, topk=6, MXFP8 dispatch & combine).
        self.assertEqual(hw.hidden_size, 5120)
        self.assertEqual(hw.topk, 6)
        self.assertEqual(hw.dispatch_bytes_per_route, 5280)
        self.assertEqual(hw.combine_bytes_per_route, 5280)
        self.assertEqual(route_payload_bytes(5120, "bf16"), 10240)
        self.assertEqual(route_payload_bytes(5120, "mxfp4"), 2720)

        rec = recommend_verify_tbo_params(shadow_deflection=0.20, hw=hw)
        self.assertEqual(rec["recommended_reserve_sms"], 8)
        self.assertIsNotNone(rec["recommended_min_tokens"])
        self.assertEqual(rec["dispatch_bytes_per_route"], 5280)
        self.assertEqual(rec["combine_bytes_per_route"], 5280)

        est_mxfp8 = estimate_verify_tbo_layer(1024, shadow_deflection=0.20, reserve_sms=8, hw=hw)
        self.assertGreater(est_mxfp8.dual_tbo_speedup, 1.05)
        self.assertGreater(est_mxfp8.cross_layer_speedup, est_mxfp8.dual_tbo_speedup)

        hw_bf16 = VerifyTboHardwareProfile(combine_codec="bf16")
        est_bf16 = estimate_verify_tbo_layer(1024, shadow_deflection=0.20, reserve_sms=8, hw=hw_bf16)
        self.assertGreater(est_bf16.single_strip_layer_us, est_mxfp8.single_strip_layer_us)

        est_elastic = estimate_verify_tbo_layer(1024, shadow_deflection=0.50, reserve_sms=8, hw=hw)
        self.assertLess(est_elastic.dual_tbo_layer_us, est_mxfp8.dual_tbo_layer_us)
        self.assertLess(est_elastic.exposed_pcie_fraction, est_mxfp8.exposed_pcie_fraction)

    def test_invalid_inputs_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            estimate_verify_tbo_layer(0)
        with self.assertRaises(ValueError):
            estimate_verify_tbo_layer(512, shadow_deflection=1.0)
        with self.assertRaises(ValueError):
            estimate_verify_tbo_layer(512, shadow_deflection=float("nan"))
        with self.assertRaises(ValueError):
            estimate_verify_tbo_layer(512, reserve_sms=33)
        with self.assertRaises(ValueError):
            route_payload_bytes(5120, "fp32")


if __name__ == "__main__":
    unittest.main()

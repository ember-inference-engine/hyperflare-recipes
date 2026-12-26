"""Pure-stdlib checks for the DeepSeek V4.1 split mHC declaration preseed planner."""

from __future__ import annotations

import ast
import importlib.util
import math
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PLANNER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "split_mhc_preseed.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "bootstrap.py"
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


planner = _load_module("deepseek41_split_mhc_preseed_test", PLANNER_PATH)


def _spec_bytes(specs) -> int:
    # Every split mHC declaration base is fp8 or uint8: one byte per element.
    return sum(math.prod(shape) for _, shape, _ in specs)


def _family_specs(prefix: str, rows: int):
    return planner._family_declaration_specs(prefix, rows)


def _expected_specs(attn_rows: int, shared_rows: int):
    return _family_specs("attn", attn_rows) + _family_specs("ffn", shared_rows)


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


def _calls(node: ast.AST, name: str) -> list[ast.Call]:
    return [
        call for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == name
    ]


class SplitMhcDeclarationPlannerTests(unittest.TestCase):
    def test_specs_match_decoder_mxfp8_shapes_and_role_names(self):
        specs = planner.split_mhc_declaration_specs(29)
        self.assertEqual(specs, (
            ("split_mhc.attn_vals", (29, 5120), "float8_e4m3fn"),
            ("split_mhc.attn_srows", (1, 29, 160), "uint8"),
            ("split_mhc.attn_smma", (1, 1, 40, 32, 4, 4), "uint8"),
            ("split_mhc.ffn_vals", (29, 5120), "float8_e4m3fn"),
            ("split_mhc.ffn_srows", (1, 29, 160), "uint8"),
            ("split_mhc.ffn_smma", (1, 1, 40, 32, 4, 4), "uint8"),
        ))
        self.assertEqual(planner.split_mhc_declaration_bytes(29), 347_200)

    def test_shape_rounding_and_byte_formula(self):
        for rows in (49, 128, 129, 640, 1792, 3200):
            specs = planner.split_mhc_declaration_specs(rows)
            expected_bytes = 2 * (5280 * rows + 20480 * ((rows + 127) // 128))
            self.assertEqual(planner.split_mhc_declaration_bytes(rows), expected_bytes)
            self.assertEqual(_spec_bytes(specs), expected_bytes)
            self.assertEqual(specs[2][1], (1, (rows + 127) // 128, 40, 32, 4, 4))
            self.assertEqual(specs[1][1], (1, rows, 160))
        self.assertEqual(planner.split_mhc_declaration_bytes(128) == 1_392_640, True)
        self.assertEqual(planner.split_mhc_declaration_bytes(129) == 1_444_160, True)
        self.assertEqual(planner.split_mhc_declaration_bytes(640) == 6_963_200, True)
        self.assertEqual(planner.split_mhc_declaration_bytes(3200) == 34_816_000, True)

    def test_hidden_size_is_parameterized(self):
        for hidden in (4096, 5120, 7168):
            specs = planner.split_mhc_declaration_specs(129, hidden_size=hidden)
            self.assertEqual(specs[0][1], (129, hidden))
            self.assertEqual(specs[1][1], (1, 129, hidden // 32))
            self.assertEqual(specs[2][1], (1, 2, hidden // 128, 32, 4, 4))
            expected = 2 * (hidden * 129 + (hidden // 32) * 129 + 2 * (hidden // 128) * 32 * 4 * 4)
            self.assertEqual(planner.split_mhc_declaration_bytes(129, hidden_size=hidden), expected)

    def test_specs_and_planner_validate_inputs(self):
        for rows in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                planner.split_mhc_declaration_specs(rows)
        for hidden in (0, -128, 5121, True):
            with self.assertRaises(ValueError):
                planner.split_mhc_declaration_specs(29, hidden_size=hidden)
        self.assertEqual(planner.plan_split_mhc_declarations(), ())
        base = self._base()
        for field in ("attention_token_capacities", "shared_token_capacities"):
            for bad in ((-1,), (True,), (1.5,), "640", 640):
                with self.assertRaises(ValueError):
                    planner.plan_split_mhc_declarations(**{**base, field: bad})
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                planner.plan_split_mhc_declarations(**{**base, "world_size": bad})
        for field in (
            "dp_ep", "stream_overlap", "attention_mxfp8", "shared_mxfp8",
            "sm103", "split_lagged_supported",
        ):
            with self.assertRaises(ValueError):
                planner.plan_split_mhc_declarations(**{**base, field: 1})
        for hidden in (0, -128, 5121, 2048, True, 1.5):
            self.assertEqual(
                planner.plan_split_mhc_declarations(**{**base, "hidden_size": hidden}), ()
            )

    @staticmethod
    def _base(**overrides):
        values = {
            "attention_token_capacities": (8192, 3200),
            "shared_token_capacities": (4096, 640),
            "dp_ep": True,
            "world_size": 4,
            "stream_overlap": True,
            "hidden_size": 5120,
            "attention_mxfp8": True,
            "shared_mxfp8": True,
            "sm103": False,
            "split_lagged_supported": True,
        }
        values.update(overrides)
        return values

    def test_planner_selects_max_actual_capacity_per_family(self):
        specs = planner.plan_split_mhc_declarations(**self._base())
        self.assertEqual(specs, _expected_specs(3200, 4096))
        mixed = planner.plan_split_mhc_declarations(**self._base(
            attention_token_capacities=(8192, 640),
            shared_token_capacities=(8192, 3200),
        ))
        self.assertEqual(mixed, _expected_specs(640, 3200))
        cap = planner.plan_split_mhc_declarations(**self._base(
            attention_token_capacities=(4096,),
            shared_token_capacities=(49,),
        ))
        self.assertEqual(cap, _expected_specs(4096, 49))

    def test_planner_discards_capacities_above_split_lagged_limit(self):
        for capacities in (
            {"attention_token_capacities": (8192, 4097), "shared_token_capacities": (8192,)},
            {"attention_token_capacities": (5120,), "shared_token_capacities": (4100,)},
            {"attention_token_capacities": (), "shared_token_capacities": ()},
        ):
            self.assertEqual(
                planner.plan_split_mhc_declarations(**self._base(**capacities)), ()
            )

    def test_planner_gate_requires_support_and_active_dp_ep_overlap(self):
        for overrides in (
            {"dp_ep": False},
            {"world_size": 1},
            {"stream_overlap": False},
            {"sm103": True},
            {"split_lagged_supported": False},
            {"attention_mxfp8": False, "shared_mxfp8": False},
        ):
            self.assertEqual(planner.plan_split_mhc_declarations(**self._base(**overrides)), ())
        for hidden in (4096, 5120, 7168):
            self.assertNotEqual(
                planner.plan_split_mhc_declarations(**self._base(hidden_size=hidden)), ()
            )

    def test_planner_has_no_minimum_preseed_row_floor(self):
        self.assertFalse(hasattr(planner, "MIN_PRESEED_ROWS"))
        specs = planner.plan_split_mhc_declarations(**self._base(
            attention_token_capacities=(29,), shared_token_capacities=(20,)
        ))
        self.assertEqual(specs, _expected_specs(29, 20))

    def test_planner_declares_only_eligible_families_in_order(self):
        specs = planner.plan_split_mhc_declarations(**self._base())
        self.assertEqual(
            planner.plan_split_mhc_declarations(**self._base(shared_mxfp8=False)),
            specs[:3],
        )
        self.assertEqual(
            planner.plan_split_mhc_declarations(**self._base(attention_mxfp8=False)),
            specs[3:],
        )

    def test_shared_strip_rows_mirror_verify_tbo_geometry(self):
        rows = planner.split_mhc_shared_graph_rows
        self.assertEqual(
            rows(1792, mode="verify", dp_ep=True, ep_cap=4096, stream_overlap=True,
                 dp_ep_verify_tbo=True),
            896,
        )
        self.assertEqual(
            rows(1792, mode="decode", dp_ep=True, ep_cap=4096, stream_overlap=True,
                 dp_ep_verify_tbo=True),
            896,
        )
        self.assertIsNone(
            rows(3200, mode="verify", dp_ep=True, ep_cap=4096, stream_overlap=True,
                 dp_ep_verify_tbo=True)
        )
        self.assertIsNone(
            rows(3200, mode="decode", dp_ep=True, ep_cap=4096, stream_overlap=True,
                 dp_ep_verify_tbo=True)
        )
        self.assertEqual(
            rows(1792, mode="verify", dp_ep=True, ep_cap=4096, stream_overlap=True,
                 dp_ep_verify_tbo=False),
            1792,
        )
        self.assertEqual(
            rows(1792, mode="draft", dp_ep=True, ep_cap=4096, stream_overlap=True,
                 dp_ep_verify_tbo=True),
            1792,
        )
        self.assertEqual(
            rows(1792, mode="verify", dp_ep=False, ep_cap=0, stream_overlap=True,
                 dp_ep_verify_tbo=True),
            1792,
        )
        specs_1792 = planner.plan_split_mhc_declarations(**self._base(
            attention_token_capacities=(1792,), shared_token_capacities=(896,)
        ))
        self.assertEqual(specs_1792, _expected_specs(1792, 896))
        specs_3200 = planner.plan_split_mhc_declarations(**self._base(
            attention_token_capacities=(3200,), shared_token_capacities=(),
            shared_mxfp8=False,
        ))
        self.assertEqual(specs_3200, _family_specs("attn", 3200))

    def test_a16_threshold_helpers_match_decoder_rules(self):
        self.assertEqual(
            planner.split_mhc_attention_a16_max_tokens(
                paired_mxfp8=True, native_dense_activations=False), 28
        )
        self.assertEqual(
            planner.split_mhc_attention_a16_max_tokens(
                paired_mxfp8=False, native_dense_activations=False), 0
        )
        self.assertEqual(
            planner.split_mhc_attention_a16_max_tokens(
                paired_mxfp8=True, native_dense_activations=True), 0
        )
        for out_features, expected in ((1024, 48), (1025, 32), (2560, 32), (2561, 28)):
            self.assertEqual(
                planner.split_mhc_shared_a16_max_tokens(
                    out_features=out_features, native_dense_activations=False),
                expected,
            )
            self.assertEqual(
                planner.split_mhc_shared_a16_max_tokens(
                    out_features=out_features, native_dense_activations=True),
                0,
            )


class SplitMhcBootstrapWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bootstrap_tree = ast.parse(BOOTSTRAP_PATH.read_text())
        cls.decoder_tree = ast.parse(DECODER_PATH.read_text())
        cls.prepare_rank = _find_function(cls.bootstrap_tree, "prepare_rank")
        cls.helper = _find_function(cls.bootstrap_tree, "_preseed_split_mhc_declarations")
        cls.suffix = _find_function(cls.bootstrap_tree, "_preseed_decoder_suffix_examples")

    def test_bootstrap_imports_planner_and_helpers(self):
        imports = [
            node for node in ast.walk(self.bootstrap_tree)
            if isinstance(node, ast.ImportFrom)
            and node.module == "split_mhc_preseed"
        ]
        self.assertEqual(len(imports), 1)
        self.assertEqual(
            {alias.name for alias in imports[0].names},
            {
                "SPLIT_LAGGED_MAX_TOKENS",
                "SUPPORTED_HIDDEN_SIZES",
                "plan_split_mhc_declarations",
                "split_mhc_attention_a16_max_tokens",
                "split_mhc_shared_a16_max_tokens",
                "split_mhc_shared_graph_rows",
            },
        )

    def test_helper_writes_only_split_mhc_specs_via_plan(self):
        helper_source = ast.unparse(self.helper)
        for token in (
            "plan_split_mhc_declarations",
            "declaration_tensor",
            "MXFP8LinearWeight",
            "mxfp8.MXFP8Rows",
            "padded_in_features",
            "sm103_projection.is_sm103",
            "supports_split_lagged",
            "split_mhc_attention_a16_max_tokens",
            "split_mhc_shared_a16_max_tokens",
            "split_mhc_shared_graph_rows",
            "_plan_speculative_packed_schedule",
            "config.ep_slab_max_local_tokens",
            "draft_ep_max_local_tokens",
            "_roce_split_mhc_max_tokens",
            "SPLIT_LAGGED_MAX_TOKENS",
            "SUPPORTED_HIDDEN_SIZES",
            "narrow_speculation",
            "dcp_speculation",
            "narrow_weights",
            "narrow_roce",
            "config.batch_capacities",
            "config.narrow_speculative_shapes",
            "config.narrow_packed_speculative_shapes",
            "config.cp_sharded_kv_decode_capacities",
            "config.cp_sharded_kv_decode_speculative_shapes",
            "config.cp_sharded_kv_decode_packed_speculative_shapes",
            "torch.float8_e4m3fn",
            "torch.uint8",
        ):
            self.assertIn(token, helper_source)
        self.assertIn("config.dp_ep and world_size > 1 and config.stream_overlap", helper_source)
        plan_call = _calls(self.helper, "plan_split_mhc_declarations")[0]
        keywords = {keyword.arg for keyword in plan_call.keywords}
        self.assertEqual(keywords, {
            "attention_token_capacities", "shared_token_capacities", "dp_ep",
            "world_size", "stream_overlap", "hidden_size", "attention_mxfp8",
            "shared_mxfp8", "sm103", "split_lagged_supported",
        })
        for stale in (
            "decode_tokens", "request_capacity *", "draft_block_size",
            "narrow_decode_tokens", "has_decode_graph", "MIN_PRESEED_ROWS",
        ):
            self.assertNotIn(stale, helper_source)
        declaration_calls = _calls(self.helper, "declaration_tensor")
        self.assertEqual(len(declaration_calls), 1)
        self.assertEqual(
            [ast.unparse(arg) for arg in declaration_calls[0].args],
            ["examples", "role", "shape", "dtypes[dtype_name]", "device"],
        )
        self.assertNotIn("os.environ", helper_source)

    def test_prepare_rank_presees_before_catalog_graph_loop(self):
        calls = _calls(self.prepare_rank, "_preseed_split_mhc_declarations")
        self.assertEqual(len(calls), 1)
        call = calls[0]
        keywords = {keyword.arg for keyword in call.keywords}
        self.assertEqual(keywords, {
            "weights", "config", "modes", "speculation", "narrow_speculation",
            "dcp_speculation", "narrow_weights", "narrow_roce", "dcp_decode_ctx",
            "world_size", "native_dense_activations",
        })
        loops = [
            node for node in ast.walk(self.prepare_rank)
            if isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and node.target.id == "enabled"
            and isinstance(node.iter, ast.Name)
            and node.iter.id == "modes"
        ]
        self.assertGreaterEqual(len(loops), 1)
        self.assertLess(call.lineno, min(loop.lineno for loop in loops))

    def test_suffix_preseed_and_decoder_roles_remain_disjoint(self):
        suffix_source = ast.unparse(self.suffix)
        self.assertNotIn("split_mhc", suffix_source)
        decoder_roles = set()
        for call in _calls(self.decoder_tree, "declaration_tensor"):
            if (
                call.args
                and isinstance(call.args[1], ast.Constant)
                and isinstance(call.args[1].value, str)
                and call.args[1].value.startswith("split_mhc.")
            ):
                decoder_roles.add(call.args[1].value)
        planner_roles = {role for role, _, _ in planner.split_mhc_declaration_specs(49)}
        self.assertEqual(decoder_roles, planner_roles)
        self.assertEqual(len(planner_roles), 6)


if __name__ == "__main__":
    unittest.main()

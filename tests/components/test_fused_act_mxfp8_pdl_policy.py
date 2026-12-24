# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for fused-act PDL policy resolution and keyword mapping."""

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


class FusedActPdlPolicyTest(unittest.TestCase):
    def test_missing_b12x_helper_preserves_legacy_use_pdl_default(self):
        with mock.patch.dict(sys.modules, {}, clear=False):
            for name in list(sys.modules):
                if name == "b12x" or name.startswith("b12x."):
                    sys.modules.pop(name, None)
            self.assertTrue(adapter.fused_act_pdl_enabled(0))
            self.assertTrue(adapter.fused_act_pdl_enabled_for_device("cuda:0"))
            self.assertEqual(
                adapter.fused_act_pdl_compile_launch_kwargs(
                    0,
                    features=adapter.FusedActKernelFeatures(independent_pdl=False),
                ),
                {"use_pdl": True},
            )

    def test_b12x_helper_controls_policy_for_base_and_independent_pdl(self):
        fake_pdl = types.ModuleType("b12x._lib.utils.pdl")
        fake_pdl.sm120_decode_pdl_default = lambda ordinal: ordinal == 1
        b12x = types.ModuleType("b12x")
        lib = types.ModuleType("b12x._lib")
        utils = types.ModuleType("b12x._lib.utils")
        b12x.__path__ = []
        lib.__path__ = []
        utils.__path__ = []
        with mock.patch.dict(
            sys.modules,
            {
                "b12x": b12x,
                "b12x._lib": lib,
                "b12x._lib.utils": utils,
                "b12x._lib.utils.pdl": fake_pdl,
            },
        ):
            self.assertTrue(adapter.fused_act_pdl_enabled(1))
            self.assertFalse(adapter.fused_act_pdl_enabled(0))
            self.assertTrue(adapter.fused_act_pdl_enabled_for_device("cuda:1"))
            self.assertFalse(adapter.fused_act_pdl_enabled_for_device("cuda:0"))
            base = adapter.FusedActKernelFeatures(independent_pdl=False)
            self.assertEqual(
                adapter.fused_act_pdl_compile_launch_kwargs(0, features=base),
                {"use_pdl": False},
            )
            independent = adapter.FusedActKernelFeatures(independent_pdl=True)
            self.assertEqual(
                adapter.fused_act_pdl_compile_launch_kwargs(0, features=independent),
                {
                    "use_pdl": False,
                    "incoming_pdl": False,
                    "release_dependents": False,
                },
            )
            self.assertEqual(
                adapter.fused_act_pdl_compile_launch_kwargs(1, features=independent),
                {
                    "use_pdl": False,
                    "incoming_pdl": True,
                    "release_dependents": False,
                },
            )

    def test_pdl_helper_failure_fails_closed_to_disabled_pdl(self):
        fake_pdl = types.ModuleType("b12x._lib.utils.pdl")

        def _raise(_ordinal):
            raise RuntimeError("device unavailable")

        fake_pdl.sm120_decode_pdl_default = _raise
        b12x = types.ModuleType("b12x")
        lib = types.ModuleType("b12x._lib")
        utils = types.ModuleType("b12x._lib.utils")
        b12x.__path__ = []
        lib.__path__ = []
        utils.__path__ = []
        with mock.patch.dict(
            sys.modules,
            {
                "b12x": b12x,
                "b12x._lib": lib,
                "b12x._lib.utils": utils,
                "b12x._lib.utils.pdl": fake_pdl,
            },
        ):
            self.assertFalse(adapter.fused_act_pdl_enabled(0))
            self.assertEqual(
                adapter.fused_act_pdl_compile_launch_kwargs(
                    0,
                    features=adapter.FusedActKernelFeatures(independent_pdl=True),
                ),
                {
                    "use_pdl": False,
                    "incoming_pdl": False,
                    "release_dependents": False,
                },
            )


if __name__ == "__main__":
    unittest.main()

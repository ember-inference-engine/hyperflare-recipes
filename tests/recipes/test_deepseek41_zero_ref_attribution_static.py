# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for exact persistent zero-ref row attribution."""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path

_MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "hyperflare_recipes"
    / "recipes"
    / "deepseek41"
    / "zero_ref_attribution.py"
)
_SPEC = importlib.util.spec_from_file_location("deepseek41_zero_ref_attribution", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

CATALOG = _MODULE.CATALOG
MIB = _MODULE.MIB


def _attribute(rows, **kwargs):
    return _MODULE.attribute_unreferenced_rows(rows, **kwargs)


def test_142_mib_candidates_row_matches_exact_owner():
    nbytes = 2272 * 16384 * 4
    assert nbytes == 148_897_792
    assert nbytes == 142 * MIB
    result = _attribute([
        {
            "name": "device-55",
            "bytes": nbytes,
            "direct_refs": 0,
            "shape": [2272, 16384],
            "dtype": "torch.int32",
        }
    ])
    assert len(result) == 1
    row = result[0]
    assert row.status == "matched"
    assert row.nbytes == nbytes
    assert [c.owner for c in row.candidates] == ["attention.candidates"]
    assert row.candidates[0].evidence == ("shape=(2272, 16384),dtype=int32",)


def test_14_mib_projected_row_matches_exact_owner():
    nbytes = 4096 * 1792 * 2
    assert nbytes == 14_680_064
    assert nbytes == 14 * MIB
    result = _attribute([
        {
            "name": "device-13",
            "nbytes": nbytes,
            "refs": 0,
            "shape": [4096, 1792],
            "dtype": "bfloat16",
        }
    ])
    assert result[0].status == "matched"
    assert [c.owner for c in result[0].candidates] == ["attention.projected"]
    assert result[0].candidates[0].evidence == ("shape=(4096, 1792),dtype=bfloat16",)


def test_ep_slab_matches_context_geometry_and_reports_updated_exact_mib():
    context = {
        "world_size": 4,
        "max_local_tokens": 1024,
        "hidden_size": 5120,
        "topk": 6,
        "dispatch_codec": "mxfp8",
        "combine_codec": "bf16",
        "num_banks": 2,
    }
    nbytes = _MODULE._ep_slab_context_bytes(context)
    assert nbytes == 127_402_560
    assert abs(nbytes / MIB - 121.50054931640625) < 1e-9
    result = _attribute(
        [{"name": "ep-slab", "bytes": nbytes, "direct_refs": 0}],
        context=context,
    )
    assert result[0].status == "matched"
    assert [c.owner for c in result[0].candidates] == ["b12x.ep_ipc_slab"]
    assert result[0].candidates[0].evidence == ("context_bytes",)
    assert "121.5005 MiB" in result[0].candidates[0].proof


def test_ep_runtime_owned_tensors_match_by_shape_and_dtype():
    values = _attribute([
        {
            "name": "ep-values",
            "bytes": 4096 * 5120,
            "direct_refs": 0,
            "shape": [4096, 5120],
            "dtype": "torch.float8_e4m3fn",
        }
    ])
    assert values[0].status == "matched"
    assert [c.owner for c in values[0].candidates] == ["b12x.ep_values"]

    scales = _attribute([
        {
            "name": "ep-scales",
            "bytes": 4096 * 160,
            "direct_refs": 0,
            "shape": [4096, 160],
            "dtype": "uint8",
        }
    ])
    assert scales[0].status == "matched"
    assert [c.owner for c in scales[0].candidates] == ["b12x.ep_scales"]


def test_scale_scratch_uses_context_formula_not_shape_guess():
    w13_bytes = 32 * (5120 // 32) * (2 * 1024)
    context = {
        "experts": 32,
        "hidden_size": 5120,
        "local_intermediate": 1024,
    }
    result = _attribute(
        [{"name": "scale-w13", "bytes": w13_bytes, "direct_refs": 0}],
        context=context,
    )
    assert result[0].status == "matched"
    assert [c.owner for c in result[0].candidates] == ["mxfp4_csf.scale_scratch.w13"]
    assert result[0].candidates[0].evidence == ("context_bytes",)

    # Without geometry context a 3D uint8 shape is not guessed as scale scratch.
    no_context = _attribute([
        {
            "name": "scale-w13-shape-only",
            "bytes": w13_bytes,
            "direct_refs": 0,
            "shape": [32, 160, 2048],
            "dtype": "uint8",
        }
    ])
    assert no_context[0].status == "unmatched"
    assert no_context[0].candidates == ()


def test_same_shape_bf16_owners_are_reported_ambiguous():
    nbytes = 4096 * 5120 * 2
    result = _attribute([
        {
            "name": "40mib-bf16",
            "bytes": nbytes,
            "direct_refs": 0,
            "shape": [4096, 5120],
            "dtype": "bfloat16",
        }
    ])
    row = result[0]
    assert row.status == "ambiguous"
    owners = {c.owner for c in row.candidates}
    assert {
        "attention.output",
        "scratch.embedding",
        "scratch.hidden",
        "dspark.context.projected",
        "dspark.context.main",
    } <= owners
    assert "multiple_exact_owner_candidates" in row.notes


def test_only_zero_ref_filters_and_unmatched_and_missing_bytes():
    rows = [
        {"name": "live", "bytes": 4096 * 1792 * 2, "refs": 2, "shape": [4096, 1792],
         "dtype": "bfloat16"},
        {"name": "zero", "bytes": 4096 * 1792 * 2, "refs": 0, "shape": [4096, 1792],
         "dtype": "bfloat16"},
        {"name": "odd", "bytes": 12345, "refs": 0},
        {"name": "nobytes", "refs": 0},
    ]
    result = _attribute(rows)
    assert [row.name for row in result] == ["zero", "odd", "nobytes"]
    assert result[0].status == "matched"
    assert result[1].status == "unmatched"
    assert result[2].status == "unmatched"
    assert result[2].nbytes is None
    assert "missing_or_invalid_byte_count" in result[2].notes
    included = _attribute(rows, only_zero_ref=False)
    assert len(included) == 4
    assert included[0].status == "matched"


def test_shape_bytes_mismatch_is_not_silently_matched():
    result = _attribute([
        {
            "name": "corrupt",
            "bytes": 4096 * 1792 * 2,
            "refs": 0,
            "shape": [4096, 1792],
            "dtype": "float32",
        }
    ])
    assert result[0].status == "unmatched"
    assert any(note.startswith("shape_dtype_bytes_mismatch:") for note in result[0].notes)


def test_summarize_and_cli_exit_codes():
    rows = [
        {"name": "candidate", "bytes": 2272 * 16384 * 4, "refs": 0,
         "shape": [2272, 16384], "dtype": "int32"},
        {"name": "proj", "bytes": 4096 * 1792 * 2, "refs": 0,
         "shape": [4096, 1792], "dtype": "bfloat16"},
        {"name": "ambiguous", "bytes": 4096 * 5120 * 2, "refs": 0,
         "shape": [4096, 5120], "dtype": "bfloat16"},
    ]
    summary = _MODULE.summarize(_attribute(rows))
    assert summary["counts"] == {"matched": 2, "ambiguous": 1, "unmatched": 0}
    assert summary["matched_bytes"] == 2272 * 16384 * 4 + 4096 * 1792 * 2
    assert summary["ambiguous_bytes"] == 4096 * 5120 * 2
    assert summary["unmatched_bytes"] == 0

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "rows.json"
        path.write_text(json.dumps({"rows": rows, "context": {}}), encoding="utf-8")
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            assert _MODULE.main([str(path), "--require-matched"]) == 1
        parsed = json.loads(stdout.getvalue())
        assert parsed["counts"]["ambiguous"] == 1
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            assert _MODULE.main([str(path)]) == 0


def test_catalog_has_unique_owners_and_source_references():
    owners = [template.owner for template in CATALOG]
    assert len(owners) == len(set(owners))
    for template in CATALOG:
        assert "::" in template.source
        assert template.proof
        assert template.policy in {
            "declaration",
            "persistent_scratch",
            "runtime_owned_zero",
            "runtime_ipc_slab",
        }


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok", test.__name__)
    print(f"{len(tests)}/{len(tests)} passed")

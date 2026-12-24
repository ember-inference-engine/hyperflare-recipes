# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Static gate enforcing Ignition AOT's rank-local handle naming contract.

During multi-rank forward compilation, ``ignition/preparation/aot.py`` marks
process-local integer handles dynamic via its ``sources`` unbacked-sources regex
(line 853):

    sources = r'.*\\.(?:[A-Za-z0-9_]*handle|launch_order|(?:plans|quantizers)\\[\\d+\\])$'

Any attribute storing a process-local CUDA event, CUDA stream, device/host
pointer, or process address whose name does not match that pattern gets baked
into a constant-integer Dynamo guard on the compiling rank (for example,
``L['forward'].decoder.layers[1].engram.lookup.event == 1284804160`` on
``c53aa21aba``), causing ``BindingMismatch`` when every other rank loads the
compiled forward.

Whenever ``ignition/preparation/aot.py`` is available (installed package,
sibling checkout, or ``IGNITION_AOT_PATH``), this gate reads the regex directly
from that source file so both stay in sync. In pure-stdlib environments where
``ignition`` is not installed (such as the CPU ``lint`` CI job), it falls back
to the snapshot of ``aot.py:853``.
"""

from __future__ import annotations

import ast
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
SCAN_ROOT = REPO / "hyperflare_recipes"

RANK_LOCAL_ALLOW = "rank-local-handle-lint: allow"

# Snapshot of ignition/preparation/aot.py:853 used only when ignition source is
# not available on disk. When ignition/preparation/aot.py is present,
# load_aot_unbacked_sources_pattern() reads the live regex directly from it.
_FALLBACK_AOT_UNBACKED_SOURCES_PATTERN = (
    r".*\.(?:[A-Za-z0-9_]*handle|launch_order|(?:plans|quantizers)\[\d+\])$"
)

# Pre-existing audited sites on main outside the multi-rank DeepSeek-V4.1
# forward compilation path (kept explicit so any new site fails immediately):
# - DeliveredFP8Projection: single-GPU SM103 reference_engram.py path.
# - ReferenceExperts: single-GPU SM103 reference_model.py path.
# - SM103ExpertMoverRuntime: host-side persistent worker runtime, not traced.
# - SharedColumnReads: checkpoint weight-loading IPC helper, not traced.
# - _DeviceArray: __cuda_array_interface__ protocol shim for torch.as_tensor.
# - PreparedSm103RecurrentProposalHead: single-GPU SM103 inkling2_parallax cache.
# - PreparedDraft._pool_id/_session_id: __init__-only backbone identity checks.
LEGACY_RANK_LOCAL_ATTR_ALLOWLIST = frozenset(
    {
        (
            "hyperflare_recipes/components/delivered_fp8_projection.py",
            "DeliveredFP8Projection",
            "event",
        ),
        (
            "hyperflare_recipes/components/delivered_fp8_projection.py",
            "DeliveredFP8Projection",
            "events",
        ),
        (
            "hyperflare_recipes/recipes/deepseek41/reference_experts.py",
            "ReferenceExperts",
            "_sm103_aux_stream",
        ),
        (
            "hyperflare_recipes/components/sm103_expert_mover.py",
            "SM103ExpertMoverRuntime",
            "stop_flag_ptr",
        ),
        (
            "hyperflare_recipes/components/sm103_expert_mover.py",
            "SM103ExpertMoverRuntime",
            "metrics_ptr",
        ),
        (
            "hyperflare_recipes/components/weights.py",
            "SharedColumnReads",
            "pointer",
        ),
        (
            "hyperflare_recipes/components/weights.py",
            "SharedColumnReads",
            "bases",
        ),
        (
            "hyperflare_recipes/components/shared_pages.py",
            "_DeviceArray",
            "__cuda_array_interface__",
        ),
        (
            "hyperflare_recipes/recipes/inkling2_parallax/sm103_blocks.py",
            "PreparedSm103RecurrentProposalHead",
            "_cached_ctx_ptr",
        ),
        (
            "hyperflare_recipes/recipes/minimax_m3/draft.py",
            "PreparedDraft",
            "_pool_id",
        ),
        (
            "hyperflare_recipes/recipes/minimax_m3/draft.py",
            "PreparedDraft",
            "_session_id",
        ),
    }
)

PROCESS_LOCAL_ATTRS = frozenset(
    {
        "cuda_event",
        "cuda_stream",
        "cu_event",
        "cu_stream",
        "local_ptr",
        "device_ptr",
        "host_ptr",
        "c_void_p",
    }
)

PROCESS_LOCAL_CALLS = frozenset(
    {
        "data_ptr",
        "cudaMalloc",
        "cudaHostAlloc",
        "cuMemAlloc",
        "cuMemAddressReserve",
        "cudaIpcOpenMemHandleBytes",
        "cudaIpcOpenMemHandle",
        "cuEventCreate",
        "cudaEventCreate",
        "cudaEventCreateWithFlags",
        "cuStreamCreate",
        "cudaStreamCreate",
        "cudaStreamCreateWithFlags",
        "addressof",
        "c_void_p",
    }
)

PROCESS_LOCAL_PARAM_RE = re.compile(
    r"(?:^|_)(?:cuda_event|cuda_stream|stream_handle|event_handle|ptr|addr|pointer)$"
)

TRACED_FORWARD_METHODS = frozenset({"forward", "__call__"})
DIRECT_TRACED_LOCAL_ATTRS = frozenset({"cuda_event", "cuda_stream", "data_ptr"})
DIRECT_TRACED_LOCAL_CALLS = frozenset({"addressof", "c_void_p"})


def find_ignition_aot_path() -> Path | None:
    """Locate ``ignition/preparation/aot.py`` without importing ``torch``."""
    for env_var in (
        "IGNITION_AOT_PATH",
        "IGNITION_SOURCE_ROOT",
        "HYPERFLARE_INFERENCE_ROOT",
        "RUNTIME_REPO",
    ):
        raw = os.environ.get(env_var)
        if not raw:
            continue
        base = Path(raw)
        for cand in (
            base,
            base / "ignition" / "preparation" / "aot.py",
            base / "preparation" / "aot.py",
        ):
            if cand.is_file():
                return cand

    spec = importlib.util.find_spec("ignition")
    if spec is not None:
        roots: list[Path] = []
        if spec.submodule_search_locations:
            roots.extend(Path(loc) for loc in spec.submodule_search_locations)
        if spec.origin:
            roots.append(Path(spec.origin).parent)
        for root in roots:
            cand = root / "preparation" / "aot.py"
            if cand.is_file():
                return cand

    for sibling in (
        "hyperflare-inference",
        "up-hyperflare-inference",
        "runtime",
        "ignition",
    ):
        for parent in (REPO, REPO.parent):
            cand = parent / sibling / "ignition" / "preparation" / "aot.py"
            if cand.is_file():
                return cand
    return None


def _extract_regex_literal(expr: ast.AST) -> str | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "compile"
        and expr.args
        and isinstance(expr.args[0], ast.Constant)
        and isinstance(expr.args[0].value, str)
    ):
        return expr.args[0].value
    return None


def _looks_like_unbacked_sources_regex(value: str) -> bool:
    if "handle" not in value:
        return False
    if r"\." not in value and ".*" not in value:
        return False
    try:
        re.compile(value)
    except re.error:
        return False
    return True


def extract_aot_unbacked_sources_pattern(
    source: str, filename: str = "ignition/preparation/aot.py"
) -> str:
    """Parse ``ignition/preparation/aot.py`` and return its unbacked-sources regex."""
    tree = ast.parse(source, filename=filename)
    found: list[str] = []

    def _record(val: str | None) -> None:
        if val is not None and _looks_like_unbacked_sources_regex(val):
            if val not in found:
                found.append(val)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name) and "source" in target.id.lower()
                for target in node.targets
            ):
                _record(_extract_regex_literal(node.value))
        elif isinstance(node, ast.AnnAssign):
            if (
                isinstance(node.target, ast.Name)
                and "source" in node.target.id.lower()
                and node.value is not None
            ):
                _record(_extract_regex_literal(node.value))
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg and "source" in kw.arg.lower():
                    _record(_extract_regex_literal(kw.value))

    if not found:
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "launch_order" in node.value:
                    _record(node.value)

    if len(found) != 1:
        raise ValueError(
            f"expected exactly 1 unbacked-sources regex in {filename}, "
            f"found {len(found)}: {found!r}"
        )
    return found[0]


def load_aot_unbacked_sources_pattern() -> tuple[re.Pattern[str], Path | None]:
    """Load the compiled unbacked-sources regex from ``aot.py`` (or fallback)."""
    aot_path = find_ignition_aot_path()
    if aot_path is not None:
        pattern_str = extract_aot_unbacked_sources_pattern(
            aot_path.read_text(encoding="utf-8"), str(aot_path)
        )
        return re.compile(pattern_str), aot_path
    return re.compile(_FALLBACK_AOT_UNBACKED_SOURCES_PATTERN), None


def _is_data_ptr_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "data_ptr"
    )


def _is_sequence_expr(node: ast.AST) -> bool:
    if isinstance(node, (ast.Tuple, ast.List, ast.ListComp, ast.GeneratorExp)):
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("tuple", "list")
    ):
        return True
    return False


def _expr_process_local_origin(
    node: ast.AST,
    tainted_names: set[str],
    tainted_self: set[str],
) -> str | None:
    if isinstance(node, ast.BinOp):
        # Difference of two pointers is a relative byte offset, not a process address.
        if (
            isinstance(node.op, ast.Sub)
            and _is_data_ptr_call(node.left)
            and _is_data_ptr_call(node.right)
        ):
            return None
        # Remainder modulo an alignment constant is an alignment offset, not an address.
        if isinstance(node.op, ast.Mod):
            return None
    if isinstance(node, (ast.Compare, ast.BoolOp)):
        return None
    if isinstance(node, ast.Subscript):
        # Subscripting a tainted container yields a tainted element, whereas
        # looking up an untainted cache keyed by id()/data_ptr() does not.
        return _expr_process_local_origin(node.value, tainted_names, tainted_self)
    if isinstance(node, ast.Call):
        fn_unparsed = ast.unparse(node.func)
        if fn_unparsed in (
            "torch.tensor",
            "torch.as_tensor",
            "bool",
            "isinstance",
            "hasattr",
            "math.gcd",
            "gcd",
        ):
            return None
        if isinstance(node.func, ast.Name) and node.func.id == "id":
            return "id(...)"
        if isinstance(node.func, ast.Attribute) and node.func.attr in PROCESS_LOCAL_CALLS:
            return f".{node.func.attr}()"
        if isinstance(node.func, ast.Name) and node.func.id in PROCESS_LOCAL_CALLS:
            return f"{node.func.id}()"
    if isinstance(node, ast.Attribute):
        if node.attr in PROCESS_LOCAL_ATTRS:
            return f".{node.attr}"
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and node.attr in tainted_self
        ):
            return f"self.{node.attr}"
    if isinstance(node, ast.Name) and node.id in tainted_names:
        return node.id
    for child in ast.iter_child_nodes(node):
        hit = _expr_process_local_origin(child, tainted_names, tainted_self)
        if hit is not None:
            return hit
    return None


def _iter_stmts_in_order(stmts: list[ast.stmt]):
    for stmt in stmts:
        yield stmt
        if isinstance(
            stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)
        ):
            yield from _iter_stmts_in_order(stmt.body)
            if hasattr(stmt, "orelse"):
                yield from _iter_stmts_in_order(stmt.orelse)
        elif isinstance(stmt, ast.Try):
            yield from _iter_stmts_in_order(stmt.body)
            for handler in stmt.handlers:
                yield from _iter_stmts_in_order(handler.body)
            yield from _iter_stmts_in_order(stmt.orelse)
            yield from _iter_stmts_in_order(stmt.finalbody)


def _extract_self_attr_name(target: ast.AST) -> str | None:
    if (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
    ):
        return target.attr
    if (
        isinstance(target, ast.Subscript)
        and isinstance(target.value, ast.Attribute)
        and isinstance(target.value.value, ast.Name)
        and target.value.value.id == "self"
        and target.value.attr == "__dict__"
        and isinstance(target.slice, ast.Constant)
        and isinstance(target.slice.value, str)
    ):
        return target.slice.value
    return None


def find_rank_local_attr_violations(
    source: str,
    rel_path: str,
    pattern: re.Pattern[str],
    *,
    allowlist: frozenset[tuple[str, str, str]] = LEGACY_RANK_LOCAL_ATTR_ALLOWLIST,
    matched_allowlist: set[tuple[str, str, str]] | None = None,
) -> list[str]:
    """Return violations for rank-local event/stream/pointer/address attributes."""
    lines = source.splitlines()
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []

    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        tainted_self: set[str] = set()
        for fn in cls.body:
            if not isinstance(fn, ast.FunctionDef):
                continue

            # 1. Check direct reads of process-local attributes in forward/__call__.
            if fn.name in TRACED_FORWARD_METHODS:
                for node in ast.walk(fn):
                    direct_hit: str | None = None
                    if (
                        isinstance(node, ast.Attribute)
                        and node.attr in DIRECT_TRACED_LOCAL_ATTRS
                    ):
                        direct_hit = ast.unparse(node)
                    elif isinstance(node, ast.Call):
                        if (
                            isinstance(node.func, ast.Attribute)
                            and node.func.attr in DIRECT_TRACED_LOCAL_CALLS
                        ):
                            direct_hit = ast.unparse(node)
                        elif (
                            isinstance(node.func, ast.Name)
                            and node.func.id in DIRECT_TRACED_LOCAL_CALLS
                        ):
                            direct_hit = ast.unparse(node)
                    if direct_hit is None:
                        continue
                    line = lines[node.lineno - 1] if node.lineno <= len(lines) else ""
                    if RANK_LOCAL_ALLOW in line:
                        continue
                    violations.append(
                        f"{rel_path}:{node.lineno}: {cls.name}.{fn.name} reads "
                        f"process-local value ({direct_hit!r}) directly during forward "
                        "tracing; store it in __init__ under an aot.py *handle name"
                    )

            # 2. Check attribute assignments storing process-local handles/addresses.
            tainted_names: set[str] = set()
            for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
                if PROCESS_LOCAL_PARAM_RE.search(arg.arg):
                    tainted_names.add(arg.arg)

            for stmt in _iter_stmts_in_order(fn.body):
                targets: list[ast.AST] = []
                value: ast.AST | None = None
                if isinstance(stmt, ast.Assign):
                    targets = list(stmt.targets)
                    value = stmt.value
                elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                    targets = [stmt.target]
                    value = stmt.value
                elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                    call = stmt.value
                    if (
                        isinstance(call.func, ast.Name)
                        and call.func.id == "setattr"
                        and len(call.args) == 3
                        and isinstance(call.args[0], ast.Name)
                        and call.args[0].id == "self"
                        and isinstance(call.args[1], ast.Constant)
                        and isinstance(call.args[1].value, str)
                    ):
                        targets = [
                            ast.Attribute(
                                value=ast.Name(id="self", ctx=ast.Load()),
                                attr=call.args[1].value,
                                ctx=ast.Store(),
                            )
                        ]
                        value = call.args[2]

                if value is None:
                    continue

                pairs: list[tuple[ast.AST, ast.AST]] = []
                for target in targets:
                    if (
                        isinstance(target, (ast.Tuple, ast.List))
                        and isinstance(value, (ast.Tuple, ast.List))
                        and len(target.elts) == len(value.elts)
                    ):
                        pairs.extend(zip(target.elts, value.elts, strict=True))
                    else:
                        pairs.append((target, value))

                for target, rhs in pairs:
                    origin = _expr_process_local_origin(rhs, tainted_names, tainted_self)
                    if origin is None:
                        if isinstance(target, ast.Name):
                            tainted_names.discard(target.id)
                        else:
                            attr_name = _extract_self_attr_name(target)
                            if attr_name is not None:
                                tainted_self.discard(attr_name)
                        continue
                    is_seq = _is_sequence_expr(rhs)
                    if isinstance(target, ast.Name):
                        tainted_names.add(target.id)
                        continue
                    attr_name = _extract_self_attr_name(target)
                    if attr_name is None:
                        continue
                    tainted_self.add(attr_name)
                    probe = (
                        f"L['forward'].{attr_name}[0]"
                        if is_seq
                        else f"L['forward'].{attr_name}"
                    )
                    if pattern.match(probe):
                        continue
                    line = lines[stmt.lineno - 1] if stmt.lineno <= len(lines) else ""
                    if RANK_LOCAL_ALLOW in line:
                        continue
                    key = (rel_path, cls.name, attr_name)
                    if key in allowlist:
                        if matched_allowlist is not None:
                            matched_allowlist.add(key)
                        continue
                    violations.append(
                        f"{rel_path}:{stmt.lineno}: {cls.name}.{attr_name} stores "
                        f"process-local value ({origin}) whose guard source {probe!r} "
                        f"does not match ignition/preparation/aot.py unbacked-sources "
                        f"pattern {pattern.pattern!r}"
                    )
    return violations


def _iter_py_files(root: Path):
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        yield path


class RankLocalAotHandlesTest(unittest.TestCase):
    def test_production_rank_local_attributes_match_aot_unbacked_pattern(self) -> None:
        pattern, _ = load_aot_unbacked_sources_pattern()
        violations: list[str] = []
        matched_allowlist: set[tuple[str, str, str]] = set()
        for path in _iter_py_files(SCAN_ROOT):
            rel = str(path.relative_to(REPO))
            violations.extend(
                find_rank_local_attr_violations(
                    path.read_text(encoding="utf-8"),
                    rel,
                    pattern,
                    matched_allowlist=matched_allowlist,
                )
            )
        self.assertEqual(violations, [], "\n".join(violations))
        stale = sorted(LEGACY_RANK_LOCAL_ATTR_ALLOWLIST - matched_allowlist)
        self.assertEqual(
            stale,
            [],
            f"Remove stale entries from LEGACY_RANK_LOCAL_ATTR_ALLOWLIST: {stale}",
        )

    def test_engram_row_shard_lookup_uses_aot_handle_contract(self) -> None:
        pattern, _ = load_aot_unbacked_sources_pattern()
        path = REPO / "hyperflare_recipes" / "components" / "engram_row_shard_lookup.py"
        rel = str(path.relative_to(REPO))
        source = path.read_text(encoding="utf-8")
        violations = find_rank_local_attr_violations(
            source, rel, pattern, allowlist=frozenset()
        )
        self.assertEqual(violations, [], "\n".join(violations))
        self.assertIn("self.handle = int(inputs.ready.cuda_event)", source)
        self.assertNotIn("self.event", source)
        self.assertIsNotNone(
            pattern.match("L['forward'].decoder.layers[1].engram.lookup.handle")
        )
        self.assertIsNone(
            pattern.match("L['forward'].decoder.layers[1].engram.lookup.event")
        )

    def test_extract_pattern_reads_live_aot_source_and_tracks_changes(self) -> None:
        standard_aot = (
            "def _aot_compile(fn):\n"
            "    sources = r'.*\\.(?:[A-Za-z0-9_]*handle|launch_order|(?:plans|quantizers)\\[\\d+\\])$'\n"
            "    return sources\n"
        )
        tightened_aot = (
            "def _aot_compile(fn):\n"
            "    sources = r'.*\\.(?:[A-Za-z0-9_]*rank_handle)$'\n"
            "    return sources\n"
        )
        sample_component = (
            "class PreparedExample:\n"
            "    def __init__(self, inputs):\n"
            "        self.handle = int(inputs.ready.cuda_event)\n"
        )
        rank_handle_component = (
            "class PreparedExample:\n"
            "    def __init__(self, inputs):\n"
            "        self.rank_handle = int(inputs.ready.cuda_event)\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            aot_file = root / "ignition" / "preparation" / "aot.py"
            aot_file.parent.mkdir(parents=True)
            aot_file.write_text(standard_aot, encoding="utf-8")

            # 1. Read via IGNITION_AOT_PATH env override.
            with mock.patch.dict(os.environ, {"IGNITION_AOT_PATH": str(aot_file)}):
                pattern, resolved = load_aot_unbacked_sources_pattern()
            self.assertEqual(resolved, aot_file)
            self.assertEqual(pattern.pattern, _FALLBACK_AOT_UNBACKED_SOURCES_PATTERN)
            self.assertEqual(
                find_rank_local_attr_violations(
                    sample_component, "synthetic/ex.py", pattern, allowlist=frozenset()
                ),
                [],
            )

            # 2. Read via importlib.util.find_spec("ignition") without importing torch.
            fake_spec = importlib.machinery.ModuleSpec(
                "ignition",
                loader=None,
                origin=str(root / "ignition" / "__init__.py"),
                is_package=True,
            )
            fake_spec.submodule_search_locations = [str(root / "ignition")]
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k
                not in (
                    "IGNITION_AOT_PATH",
                    "IGNITION_SOURCE_ROOT",
                    "HYPERFLARE_INFERENCE_ROOT",
                    "RUNTIME_REPO",
                )
            }
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.object(
                    importlib.util, "find_spec", return_value=fake_spec
                ),
            ):
                pattern_spec, resolved_spec = load_aot_unbacked_sources_pattern()
            self.assertEqual(resolved_spec, aot_file)
            self.assertEqual(
                pattern_spec.pattern, _FALLBACK_AOT_UNBACKED_SOURCES_PATTERN
            )

            # 3. Verify tightening aot.py immediately causes self.handle to fail.
            aot_file.write_text(tightened_aot, encoding="utf-8")
            with mock.patch.dict(os.environ, {"IGNITION_AOT_PATH": str(aot_file)}):
                tight_pattern, _ = load_aot_unbacked_sources_pattern()
            self.assertEqual(
                len(
                    find_rank_local_attr_violations(
                        sample_component,
                        "synthetic/ex.py",
                        tight_pattern,
                        allowlist=frozenset(),
                    )
                ),
                1,
            )
            self.assertEqual(
                find_rank_local_attr_violations(
                    rank_handle_component,
                    "synthetic/ex.py",
                    tight_pattern,
                    allowlist=frozenset(),
                ),
                [],
            )

            # 4. Fail closed if aot.py exists but lacks a valid regex.
            with self.assertRaises(ValueError):
                extract_aot_unbacked_sources_pattern("sources = 'not_a_handle_regex'\n")

        # 5. If real ignition/preparation/aot.py is installed here, verify it parses.
        real_aot = find_ignition_aot_path()
        if real_aot is not None:
            real_pattern, resolved_real = load_aot_unbacked_sources_pattern()
            self.assertEqual(resolved_real, real_aot)
            self.assertIsNotNone(
                real_pattern.match("L['forward'].decoder.layers[1].engram.lookup.handle")
            )
            self.assertIsNone(
                real_pattern.match("L['forward'].decoder.layers[1].engram.lookup.event")
            )

    def test_negative_reproduces_c53aa21aba_and_pointer_address_variants(self) -> None:
        pattern, _ = load_aot_unbacked_sources_pattern()
        broken = """
import ctypes

class PreparedRowShardEngramLookup:
    def __init__(self, inputs, stream, tensor, buf, raw_ptr):
        self.event = int(inputs.ready.cuda_event)
        ev = inputs.ready.cuda_event
        self.cached_ev = int(ev)
        self.events = tuple(x.cuda_event for x in inputs.ready_parts)
        self.aux_stream = int(stream.cuda_stream)
        self.buf_ptr = int(tensor.data_ptr())
        self.obj_addr = ctypes.addressof(buf)
        self.peer_base = raw_ptr
        self.proc_id = id(tensor)
        self.tuple_event, self.other = int(inputs.ready.cuda_event), 7
        setattr(self, "dyn_event", int(inputs.ready.cuda_event))
        self.__dict__["dict_ptr"] = tensor.data_ptr()

    def __call__(self, x):
        return (self.ready.cuda_event, x.data_ptr())
"""
        hits = find_rank_local_attr_violations(
            broken, "synthetic/engram_row_shard_lookup.py", pattern, allowlist=frozenset()
        )
        # 11 bad attribute stores + 2 direct reads in __call__
        self.assertEqual(len(hits), 13, "\n".join(hits))
        for expected in (
            "PreparedRowShardEngramLookup.event",
            "PreparedRowShardEngramLookup.cached_ev",
            "PreparedRowShardEngramLookup.events",
            "PreparedRowShardEngramLookup.aux_stream",
            "PreparedRowShardEngramLookup.buf_ptr",
            "PreparedRowShardEngramLookup.obj_addr",
            "PreparedRowShardEngramLookup.peer_base",
            "PreparedRowShardEngramLookup.proc_id",
            "PreparedRowShardEngramLookup.tuple_event",
            "PreparedRowShardEngramLookup.dyn_event",
            "PreparedRowShardEngramLookup.dict_ptr",
            "self.ready.cuda_event",
            "x.data_ptr",
        ):
            self.assertTrue(
                any(expected in hit for hit in hits),
                f"expected {expected!r} in violations:\n" + "\n".join(hits),
            )

    def test_positive_accepts_aot_matching_handles_and_relative_offsets(self) -> None:
        pattern, _ = load_aot_unbacked_sources_pattern()
        safe = """
import math

class PreparedSafeOp:
    def __init__(self, inputs, stream, tensor, backing, states, cache, plan):
        self.handle = int(inputs.ready.cuda_event)
        self.event_handle = int(inputs.ready.cuda_event)
        self.stream_handle = int(stream.cuda_stream)
        self.ptr_handle = int(tensor.data_ptr())
        self.plans = [plan.handle]
        self.state_offsets = tuple(s.data_ptr() - backing.data_ptr() for s in states)
        self.alignment = math.gcd(4, tensor.data_ptr() // 4)
        key = (tensor.data_ptr(), id(backing))
        self.cached_weight = cache[key]
        self.same_backing = tensor.data_ptr() == backing.data_ptr()
"""
        hits = find_rank_local_attr_violations(
            safe, "synthetic/safe_op.py", pattern, allowlist=frozenset()
        )
        self.assertEqual(hits, [], "\n".join(hits))


if __name__ == "__main__":
    unittest.main()

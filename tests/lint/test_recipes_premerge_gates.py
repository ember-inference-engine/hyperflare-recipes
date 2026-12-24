# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only CPU pre-merge static gates for DeepSeek-V4.1 recipes and components.

Targets the exact defect classes that previously escaped review + CPU CI and
failed only on the 4x RTX PRO 6000 cards (Refs david/ember#2479, c138963):

1. Forward-trace `_Unavailable` runtime isolation (recipes `517d76ca` / fix
   `9140009a`): during subprocess forward compilation Ignition replaces
   process-local runtime objects with `_Unavailable` whose `__getattr__` raises
   `RuntimeError` (not `AttributeError`), so `getattr(self.runtime, ..., None)`
   crashes forward tracing unless capabilities were snapshotted in `__init__`.
2. Custom-op `.register_fake` pairing: every `@torch.library.custom_op` must
   register a fake-tensor kernel so `make_fx` / Dynamo tracing stays sound.
3. Catalog-construction weight-allocation leaks (recipes `#217` / fix
   `18093506`): uncached `torch.cat`/`torch.stack`/`.clone()`/`.contiguous()` on
   weight tensors inside `Prepared*.__init__` executes per `(graph, layer)` across
   the 227-graph catalog and can leak 36-40 GiB VRAM/card.
4. Triton `.warmup(kw=torch.<dtype>)` and in-loop `tl.constexpr` reassignment
   (flashinfer `880651752` / `#426` class applied to recipe Triton kernels).
5. Known cross-repo `b12x` keyword contracts (`e77db33d`: `with_shadow_map=`).
6. `prepare_call` `PreparedCall.owners` retaining declaration or scratch tensor
   views: b12x copies those owners onto `plan._prepared.owners` for the plan
   lifetime, pinning scratch slabs after preparation clears its declaration
   dictionaries.

Runs with pure Python 3.12 stdlib (zero `torch`/`triton`/GPU dependencies) in
under 1 second inside `.github/workflows/python-cpu.yml`'s `lint` job.
"""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

REPO = Path(__file__).resolve().parents[2]
SCAN_ROOTS = (
    REPO / "hyperflare_recipes" / "recipes" / "deepseek41",
    REPO / "hyperflare_recipes" / "components",
)
ALL_RECIPES_ROOT = REPO / "hyperflare_recipes"

TRACE_RUNTIME_ALLOW = "trace-runtime-lint: allow"
WEIGHT_CACHE_ALLOW = "weight-cache-lint: allow"
TRITON_LINT_ALLOW = "triton-lint: allow"
PREPARED_OWNER_ALLOW = "prepared-owners-lint: allow"
PERSISTENT_PREPARED_OWNER_NAMES = frozenset({"runtime", "workspace", "weight", "weights"})

FORWARD_TRACED_PREFIXES = (
    "forward",
    "__call__",
    "start_",
    "finish_",
    "supports_",
    "run",
    "run_",
    "_run_",
    "_validate_",
)

# Existing bounded sites audited on main:
# - PreparedBF16GroupedOutputProjection.__init__: non-MXFP8 BF16 fallback only.
# - PreparedContext.__init__: tiny 1D per-layer kv_norm vector stack.
LEGACY_WEIGHT_ALLOC_ALLOWLIST = frozenset(
    {
        (
            "hyperflare_recipes/recipes/deepseek41/attention.py",
            "PreparedBF16GroupedOutputProjection.__init__",
        ),
        (
            "hyperflare_recipes/components/dspark.py",
            "PreparedContext.__init__",
        ),
    }
)

TORCH_DTYPES = frozenset(
    {
        "float16",
        "float32",
        "float64",
        "bfloat16",
        "half",
        "float",
        "double",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "bool",
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
    }
)


def _iter_py_files(roots: tuple[Path, ...]):
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            yield path


def _is_forward_traced_method(name: str) -> bool:
    if "runtime" in name:
        # Eager custom-op helpers like `_validate_runtime_launch` / `run_runtime`
        # execute outside forward tracing with a live runtime object.
        return False
    return any(
        name == pref or (pref.endswith("_") and name.startswith(pref))
        for pref in FORWARD_TRACED_PREFIXES
    )


def _has_cached_snapshot_guard(fn: ast.FunctionDef) -> bool:
    """Return True when a method checks an __init__-snapshotted capability first."""
    src = ast.unparse(fn)
    return (
        "getattr(self, '_runtime_" in src
        or 'getattr(self, "_runtime_' in src
        or "hasattr(self, '_expected_" in src
        or 'hasattr(self, "_expected_' in src
        or "self._runtime_" in src
    )


def find_missing_register_fake(source: str, rel_path: str) -> list[str]:
    tree = ast.parse(source, filename=rel_path)
    fake_targets: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            dec_s = ast.unparse(dec)
            if "register_fake" not in dec_s:
                continue
            if isinstance(dec, ast.Attribute) and isinstance(dec.value, ast.Name):
                fake_targets.add(dec.value.id)
            elif (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and isinstance(dec.func.value, ast.Name)
            ):
                fake_targets.add(dec.func.value.id)

    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            if "custom_op(" in ast.unparse(dec):
                if node.name not in fake_targets:
                    violations.append(
                        f"{rel_path}:{node.lineno}: custom_op {node.name!r} "
                        "has no matching .register_fake in this module"
                    )
    return violations


def find_forward_runtime_inspections(source: str, rel_path: str) -> list[str]:
    lines = source.splitlines()
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef) or not cls.name.startswith("Prepared"):
            continue
        for item in cls.body:
            if not isinstance(item, ast.FunctionDef):
                continue
            if not _is_forward_traced_method(item.name):
                continue
            if _has_cached_snapshot_guard(item):
                continue
            for node in ast.walk(item):
                hit: str | None = None
                if isinstance(node, ast.Attribute) and isinstance(
                    node.value, ast.Attribute
                ):
                    if (
                        isinstance(node.value.value, ast.Name)
                        and node.value.value.id == "self"
                        and node.value.attr == "runtime"
                    ):
                        hit = f"self.runtime.{node.attr}"
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "getattr"
                    and len(node.args) >= 2
                ):
                    arg0 = ast.unparse(node.args[0])
                    if arg0 in ("self.runtime", "runtime"):
                        hit = ast.unparse(node)
                if hit is None:
                    continue
                line = lines[node.lineno - 1] if node.lineno <= len(lines) else ""
                if TRACE_RUNTIME_ALLOW in line:
                    continue
                violations.append(
                    f"{rel_path}:{node.lineno}: {cls.name}.{item.name} inspects "
                    f"process-local runtime ({hit!r}) during forward tracing; "
                    "snapshot plain-Python capabilities in __init__ instead"
                )
    return violations


def find_uncached_init_weight_allocs(source: str, rel_path: str) -> list[str]:
    lines = source.splitlines()
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef) or not cls.name.startswith("Prepared"):
            continue
        for item in cls.body:
            if not isinstance(item, ast.FunctionDef) or item.name != "__init__":
                continue
            qual = f"{cls.name}.__init__"
            if (rel_path, qual) in LEGACY_WEIGHT_ALLOC_ALLOWLIST:
                continue
            for node in ast.walk(item):
                if not isinstance(node, ast.Call):
                    continue
                fn_s = ast.unparse(node.func)
                if not (
                    fn_s in ("torch.cat", "torch.stack")
                    or fn_s.endswith((".clone", ".contiguous"))
                ):
                    continue
                if any(kw.arg == "out" for kw in node.keywords):
                    continue
                call_s = ast.unparse(node)
                if not any(tok in call_s.lower() for tok in ("weight", "weights", "w_")):
                    continue
                line = lines[node.lineno - 1] if node.lineno <= len(lines) else ""
                if WEIGHT_CACHE_ALLOW in line:
                    continue
                violations.append(
                    f"{rel_path}:{node.lineno}: {qual} allocates derived weight "
                    f"tensor per catalog graph ({call_s[:90]!r}); cache across "
                    "catalog graphs (cf. _compressor_vg_weight) or annotate "
                    f"'# {WEIGHT_CACHE_ALLOW}'"
                )
    return violations


def find_triton_static_violations(source: str, rel_path: str) -> list[str]:
    lines = source.splitlines()
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "warmup"
        ):
            for kw in node.keywords:
                if kw.arg is None:
                    continue
                val = kw.value
                if (
                    isinstance(val, ast.Attribute)
                    and isinstance(val.value, ast.Name)
                    and val.value.id == "torch"
                    and val.attr in TORCH_DTYPES
                ):
                    line = lines[kw.lineno - 1] if kw.lineno <= len(lines) else ""
                    if TRITON_LINT_ALLOW in line:
                        continue
                    violations.append(
                        f"{rel_path}:{kw.lineno}: Triton .warmup() passes raw "
                        f"dtype keyword {kw.arg}=torch.{val.attr}; wrap in "
                        "MockTensor(torch.<dtype>, ...) instead"
                    )
        elif isinstance(node, ast.FunctionDef) and any(
            "triton.jit" in ast.unparse(d) or "autotune" in ast.unparse(d)
            for d in node.decorator_list
        ):

            def _scan_loops(stmts: list[ast.stmt], in_loop: bool) -> None:
                for st in stmts:
                    if isinstance(st, ast.AnnAssign) and in_loop:
                        if "constexpr" in ast.unparse(st.annotation):
                            line = (
                                lines[st.lineno - 1] if st.lineno <= len(lines) else ""
                            )
                            if TRITON_LINT_ALLOW not in line:
                                violations.append(
                                    f"{rel_path}:{st.lineno}: @triton.jit "
                                    f"{node.name!r} annotates tl.constexpr inside "
                                    f"a loop ({ast.unparse(st)!r})"
                                )
                    elif isinstance(st, (ast.For, ast.While)):
                        _scan_loops(st.body, True)
                        _scan_loops(st.orelse, True)
                    elif isinstance(st, ast.If):
                        _scan_loops(st.body, in_loop)
                        _scan_loops(st.orelse, in_loop)

            _scan_loops(node.body, False)
    return violations


def find_b12x_keyword_mismatches(source: str, rel_path: str) -> list[str]:
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "prime"
        ):
            for kw in node.keywords:
                if kw.arg == "with_shadow":
                    violations.append(
                        f"{rel_path}:{kw.lineno}: .prime(..., with_shadow=...) "
                        "must use exact b12x keyword 'with_shadow_map='"
                    )
    return violations


def _empty_owner_expression(node: ast.AST) -> bool:
    return isinstance(node, (ast.Tuple, ast.List)) and not node.elts


def _safe_prepared_owner_expression(node: ast.AST) -> bool:
    if _empty_owner_expression(node):
        return True
    if isinstance(node, ast.IfExp):
        return _safe_prepared_owner_expression(
            node.body
        ) and _safe_prepared_owner_expression(node.orelse)
    if isinstance(node, ast.Call):
        return ast.unparse(node.func).split(".")[-1] == "prime_owners"
    if isinstance(node, ast.Name):
        return node.id in PERSISTENT_PREPARED_OWNER_NAMES
    if isinstance(node, ast.Attribute):
        return node.attr in PERSISTENT_PREPARED_OWNER_NAMES
    if isinstance(node, (ast.Tuple, ast.List)):
        for item in node.elts:
            value = item.value if isinstance(item, ast.Starred) else item
            if isinstance(value, ast.Call):
                if ast.unparse(value.func).split(".")[-1] == "prime_owners":
                    continue
                return False
            if isinstance(value, ast.Name):
                if value.id in PERSISTENT_PREPARED_OWNER_NAMES:
                    continue
                return False
            if isinstance(value, ast.Attribute):
                if value.attr in PERSISTENT_PREPARED_OWNER_NAMES:
                    continue
                return False
            return False
        return True
    return False


def _scope_parent_map(tree: ast.AST) -> dict[int, ast.AST]:
    return {id(child): parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}


def _enclosing_scope(node: ast.AST, parents: dict[int, ast.AST]) -> ast.AST:
    parent = parents.get(id(node))
    while parent is not None and not isinstance(
        parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)
    ):
        parent = parents.get(id(parent))
    return parent


def _scope_function_defs(tree: ast.AST, parents: dict[int, ast.AST]) -> dict[tuple[int, str], list[ast.FunctionDef]]:
    defs: dict[tuple[int, str], list[ast.FunctionDef]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            scope = _enclosing_scope(node, parents)
            if scope is not None:
                defs.setdefault((id(scope), node.name), []).append(node)
    return defs


def _resolve_scope_functions(
    scope: ast.AST | None,
    name: str,
    parents: dict[int, ast.AST],
    defs: dict[tuple[int, str], list[ast.FunctionDef]],
) -> list[ast.FunctionDef]:
    while scope is not None:
        found = defs.get((id(scope), name))
        if found:
            return found
        if isinstance(scope, ast.Module):
            break
        scope = _enclosing_scope(scope, parents)
    return []


def _function_returns(node: ast.FunctionDef):
    stack = list(node.body)
    while stack:
        current = stack.pop()
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(current, ast.Return):
            yield current
        stack.extend(ast.iter_child_nodes(current))


def _collect_prepare_call_owner_leaks(
    expression: ast.AST | None,
    scope: ast.AST | None,
    parents: dict[int, ast.AST],
    defs: dict[tuple[int, str], list[ast.FunctionDef]],
    seen: set[int],
) -> list[ast.Call]:
    if expression is None:
        return []
    if isinstance(expression, ast.Call):
        func_name = ast.unparse(expression.func).split(".")[-1]
        if func_name in {"PreparedCall", "_prepare_fused_call", "oneshot_prepare_fused_call"}:
            return [expression]
        if func_name == "replace" and any(
            keyword.arg == "owners" and _empty_owner_expression(keyword.value)
            for keyword in expression.keywords
        ):
            return []
        if isinstance(expression.func, ast.Name):
            found: list[ast.Call] = []
            for fn in _resolve_scope_functions(scope, expression.func.id, parents, defs):
                if id(fn) in seen:
                    continue
                seen.add(id(fn))
                for returned in _function_returns(fn):
                    found.extend(
                        _collect_prepare_call_owner_leaks(
                            returned.value, fn, parents, defs, seen
                        )
                    )
            return found
        return []
    if isinstance(expression, ast.IfExp):
        return _collect_prepare_call_owner_leaks(
            expression.body, scope, parents, defs, seen
        ) + _collect_prepare_call_owner_leaks(
            expression.orelse, scope, parents, defs, seen
        )
    if isinstance(expression, ast.Name):
        found = []
        for fn in _resolve_scope_functions(scope, expression.id, parents, defs):
            if id(fn) in seen:
                continue
            seen.add(id(fn))
            for returned in _function_returns(fn):
                found.extend(
                    _collect_prepare_call_owner_leaks(
                        returned.value, fn, parents, defs, seen
                    )
                )
        return found
    return []


def find_prepare_call_owner_leaks(source: str, rel_path: str) -> list[str]:
    lines = source.splitlines()
    tree = ast.parse(source, filename=rel_path)
    parents = _scope_parent_map(tree)
    defs = _scope_function_defs(tree, parents)
    violations: list[str] = []
    reported: set[tuple[int, str]] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for keyword in node.keywords:
            if keyword.arg != "prepare_call":
                continue
            scope = _enclosing_scope(node, parents)
            prepared_calls: list[ast.Call] = []
            if isinstance(keyword.value, ast.Lambda):
                prepared_calls.extend(
                    _collect_prepare_call_owner_leaks(
                        keyword.value.body, keyword.value, parents, defs, set()
                    )
                )
            elif isinstance(keyword.value, ast.Name):
                for fn in _resolve_scope_functions(scope, keyword.value.id, parents, defs):
                    for returned in _function_returns(fn):
                        prepared_calls.extend(
                            _collect_prepare_call_owner_leaks(
                                returned.value, fn, parents, defs, {id(fn)}
                            )
                        )
            else:
                prepared_calls.extend(
                    _collect_prepare_call_owner_leaks(
                        keyword.value, scope, parents, defs, set()
                    )
                )
            for call in prepared_calls:
                owners = next(
                    (kw for kw in call.keywords if kw.arg == "owners"), None
                )
                if owners is None or _safe_prepared_owner_expression(owners.value):
                    continue
                span = lines[owners.lineno - 1:owners.end_lineno]
                if any(PREPARED_OWNER_ALLOW in line for line in span):
                    continue
                owner_text = ast.unparse(owners.value)
                key = (owners.lineno, owner_text)
                if key in reported:
                    continue
                reported.add(key)
                violations.append(
                    f"{rel_path}:{owners.lineno}: prepare_call PreparedCall.owners "
                    f"retains {owner_text!r}; b12x pins these owners "
                    "on plan._prepared for the plan lifetime, so restrict them to "
                    "runtime/workspace/weight owners or strip declaration views"
                )
    return violations


class RecipesPremergeGatesTest(unittest.TestCase):
    def test_custom_ops_have_register_fake(self) -> None:
        violations: list[str] = []
        for path in _iter_py_files(SCAN_ROOTS):
            rel = str(path.relative_to(REPO))
            violations.extend(find_missing_register_fake(path.read_text(), rel))
        self.assertEqual(violations, [], "\n".join(violations))

    def test_prepared_forward_methods_do_not_inspect_runtime(self) -> None:
        violations: list[str] = []
        for path in _iter_py_files(SCAN_ROOTS):
            rel = str(path.relative_to(REPO))
            violations.extend(find_forward_runtime_inspections(path.read_text(), rel))
        self.assertEqual(violations, [], "\n".join(violations))

    def test_prepared_inits_do_not_allocate_uncached_weight_copies(self) -> None:
        violations: list[str] = []
        for path in _iter_py_files(SCAN_ROOTS):
            rel = str(path.relative_to(REPO))
            violations.extend(find_uncached_init_weight_allocs(path.read_text(), rel))
        self.assertEqual(violations, [], "\n".join(violations))

    def test_triton_warmup_and_constexpr_rules(self) -> None:
        violations: list[str] = []
        for path in _iter_py_files((ALL_RECIPES_ROOT,)):
            rel = str(path.relative_to(REPO))
            violations.extend(find_triton_static_violations(path.read_text(), rel))
        self.assertEqual(violations, [], "\n".join(violations))

    def test_known_b12x_keyword_contracts(self) -> None:
        violations: list[str] = []
        for path in _iter_py_files(SCAN_ROOTS):
            rel = str(path.relative_to(REPO))
            violations.extend(find_b12x_keyword_mismatches(path.read_text(), rel))
        self.assertEqual(violations, [], "\n".join(violations))

    def test_prepare_call_owners_do_not_pin_declaration_views(self) -> None:
        violations: list[str] = []
        for path in _iter_py_files((ALL_RECIPES_ROOT,)):
            rel = str(path.relative_to(REPO))
            violations.extend(find_prepare_call_owner_leaks(path.read_text(), rel))
        self.assertEqual(violations, [], "\n".join(violations))

    # --- Negative regression tests reproducing historical escaped defects ---

    def test_negative_reproduces_517d76ca_combine_start_runtime_inspection(
        self,
    ) -> None:
        broken = """
class PreparedEpAllToAll:
    @property
    def supports_async_combine(self) -> bool:
        return bool(
            self.stream_handle >= 0
            and callable(getattr(self.runtime, "combine_start", None))
            and callable(getattr(self.runtime, "combine_wait", None))
        )
"""
        hits = find_forward_runtime_inspections(broken, "synthetic/collectives.py")
        self.assertEqual(len(hits), 2, f"expected 2 hits, got {hits}")
        self.assertIn("combine_start", hits[0])

    def test_negative_reproduces_pr217_uncached_vg_weight_cat_leak(self) -> None:
        broken = """
class PreparedCompressor:
    def __init__(self, weights):
        vg_weight = torch.cat((weights["values"], weights["gates"]), dim=0).contiguous()
        self.weight = vg_weight
"""
        hits = find_uncached_init_weight_allocs(broken, "synthetic/attention.py")
        self.assertGreaterEqual(len(hits), 1, f"expected leak hit, got {hits}")

    def test_negative_reproduces_missing_register_fake(self) -> None:
        broken = """
@torch.library.custom_op("flare::broken_op", mutates_args=("out",))
def _broken_op(x, out):
    pass
"""
        hits = find_missing_register_fake(broken, "synthetic/op.py")
        self.assertEqual(len(hits), 1)

    def test_negative_reproduces_880651752_triton_dtype_kw_and_loop_constexpr(
        self,
    ) -> None:
        broken = """
@triton.jit
def k(x, N: tl.constexpr):
    for t in range(4):
        TILE_HAS_ROPE: tl.constexpr = (t * 128) > 64

def compile_it():
    k.warmup(x, LIVE_TOKENS=torch.int32)
"""
        hits = find_triton_static_violations(broken, "synthetic/triton_k.py")
        self.assertEqual(len(hits), 2, f"expected 2 hits, got {hits}")

    def test_negative_reproduces_e77db33d_prime_with_shadow_typo(self) -> None:
        broken = """
def init_rt(runtime):
    runtime.prime(has_addend=True, with_shadow=True)
"""
        hits = find_b12x_keyword_mismatches(broken, "synthetic/collectives.py")
        self.assertEqual(len(hits), 1)

    def test_negative_reproduces_prepare_call_declaration_owner_pin(self) -> None:
        broken = """
def init(self, partial, lse, output, *, runtime, session):
    declare(session, (self.plan.request(name="lse",
        prepare_call=lambda state: PreparedCall(
            run=lambda: state.run(**call), output=output,
            owners=(runtime, partial, lse, output))),))
"""
        hits = find_prepare_call_owner_leaks(broken, "synthetic/head_exchange.py")
        self.assertEqual(len(hits), 1, f"expected 1 hit, got {hits}")
        self.assertIn("partial", hits[0])

    def test_fused_collective_must_not_publish_output(self) -> None:
        broken = """
request(prepare_call=lambda state: _prepare_fused_call(
    state, out=output, owners=(runtime, output)))
"""
        hits = find_prepare_call_owner_leaks(broken, "synthetic/collectives.py")
        self.assertEqual(len(hits), 1)
        self.assertIn("output", hits[0])

    def test_prepare_call_owner_guard_accepts_stripped_and_prime_owners(self) -> None:
        safe = """
def init(self, source, output, workspace, scratch, binding, *, runtime, session):
    def prepare(state):
        return PreparedCall(run=lambda: state.run(source, out=output), output=output,
                            owners=(runtime,))
    def benchmark(state):
        return PreparedCall(run=lambda: state.run(source, out=output),
                            owners=(source, output))
    def prime(state):
        return PreparedCall(run=lambda: state.run(source, out=output),
                            owners=prime_owners(workspace, scratch, binding))
    declare(session, (self.plan.request(
        name="safe",
        prepare_call=lambda state: replace(benchmark(state), owners=()),
    ),))
    declare(session, (self.plan.request(name="prime", prepare_call=prime),))
    declare(session, (self.plan.request(name="plain", prepare_call=prepare),))
"""
        hits = find_prepare_call_owner_leaks(safe, "synthetic/safe.py")
        self.assertEqual(hits, [], "\n".join(hits))


if __name__ == "__main__":
    unittest.main()

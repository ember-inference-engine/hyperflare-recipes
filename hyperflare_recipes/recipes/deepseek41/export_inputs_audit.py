# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Explicit export-kit inputs, adapted from contributor and contributor.

See Ember tools/export-kit/preflight.py (Apache-2.0) and the cache layout in
1190-unified-export-kit.md. Never discover an input path from a replay command.
"""

import hashlib
import os
from pathlib import Path
import re
import tomllib


MAX_NAMES = 65536
MAX_BYTES = 4 << 20


def _read(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"{path}: exceeds {MAX_BYTES} bytes")
    return data.decode("utf-8"), {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}


def command_option(tokens, name):
    values = []
    for index, token in enumerate(tokens):
        if token == "--":
            break
        flag, sep, value = token.partition("=")
        if flag == name:
            if not sep:
                if index + 1 == len(tokens) or tokens[index + 1].startswith("--"):
                    raise ValueError(f"{name} requires a value")
                value = tokens[index + 1]
            values.append(value)
    if len(values) > 1:
        raise ValueError(f"ambiguous repeated {name}")
    return values[0] if values else None


def selector_count(value):
    if not value or value.startswith(",") or value.endswith(",") or ",," in value:
        raise ValueError("--graph-allow-list contains an empty name")
    count = value.count(",") + 1
    if count > MAX_NAMES:
        raise ValueError(f"--graph-allow-list has {count} names, limit {MAX_NAMES}")
    if re.search(r"[\s\x00-\x1f\x7f-\x9f/\\]", value) or len(set(value.split(","))) != count:
        raise ValueError("--graph-allow-list names must be unique without whitespace, controls or path separators")
    return count


def _forwards(root, manifest, issues):
    text, record = _read(manifest)
    expected = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        digest, sep, name = line.partition("  ")
        if (not sep or not re.fullmatch(r"[0-9a-f]{64}", digest) or not name.endswith(".bin")
                or name != name.strip() or "/" in name or "\\" in name or name in expected):
            raise ValueError(f"invalid or duplicate forward manifest entry: {name!r}")
        expected[name] = digest
    if not expected or root.is_symlink() or not root.is_dir():
        raise ValueError("expected a nonempty forward manifest and a real staging directory")
    found = set()

    def failed(error):
        raise error

    for base, dirs, files in os.walk(root, onerror=failed):
        for name in sorted(dirs + files):
            path = Path(base) / name
            if path.is_symlink() or "donor" in name.lower():
                issues.append(f"unexpected symlink or donor artifact: {path}")
            elif name.endswith(".bin"):
                if path.is_file() and not path.stat().st_size:
                    issues.append(f"empty forward: {name}")
                if path.parent != root or not path.is_file() or name not in expected:
                    issues.append(f"unexpected forward: {path}")
                    continue
                found.add(name)
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected[name]:
                        issues.append(f"forward digest mismatch: {name}")
    for name in sorted(expected.keys() - found):
        issues.append(f"missing forward: {name}")
    return {"root": str(root), "count": len(found), "manifest": record, "has_guards": (root / "guards").is_dir()}


def _cache_ref(value):
    if not value or value in (".", "..") or re.search(r"[\s\x00-\x1f\x7f/\\]", value):
        raise ValueError("invalid core cache reference")
    return value


def _caches(paths, model, subset, expected_ref, issues):
    preparation = paths["kernel_cache"] / "b12x/preparation"
    warm = False
    for file in sorted(preparation.iterdir()):
        if not file.is_file():
            continue
        if file.name.endswith(".progress.sqlite3"):
            wal = file.with_name(file.name + "-wal")
            shm = file.with_name(file.name + "-shm")
            if not file.stat().st_size or wal.is_file() != shm.is_file():
                issues.append(f"empty database or incomplete WAL/SHM pair: {file.name}")
            else:
                warm = True
        elif file.suffix == ".json" and file.stat().st_size:
            warm = True
    if not warm:
        issues.append(f"no preparation artifacts in {preparation}")
    core = paths["core_cache"]
    if subset:
        core /= "graph-subsets"
    ref = None
    if model is not None:
        repo = model.partition("@")[0]
        if any(part in ("", ".", "..") for part in repo.split("/")) or re.search(r"[\s\x00-\x1f\x7f\\]", repo):
            raise ValueError("expected a model repository")
        key = repo.replace("/", "_2F")
        ref = _cache_ref(_read(core / "refs" / key)[0].strip())
        if expected_ref is not None and ref != _cache_ref(expected_ref):
            issues.append("core cache reference differs from --expected-cache-ref")
        carrier = core / "models" / key / ref / "model.safetensors"
        if not carrier.is_file() or not carrier.stat().st_size:
            issues.append(f"missing or empty core cache carrier: {carrier}")
    return {"kernel_artifacts_present": warm, "core_root": str(core), "model": model, "ref": ref}


def audit_inputs(commands, options):
    issues = []
    evidence = {}
    if not commands:
        raise ValueError("file evidence requires an explicit export command")
    selectors = [command_option(tokens, "--graph-allow-list") for _, tokens in commands]
    if options.selector:
        raw, record = _read(options.selector)
        text = raw.removesuffix("\n").removesuffix("\r")
        count = selector_count(text)
        if any(value != text for value in selectors):
            issues.append("--graph-allow-list must match the selector file on every command")
        if options.selector_sha256 is not None and record["sha256"] != options.selector_sha256:
            issues.append("selector digest mismatch")
        evidence["selector"] = {**record, "graph_allow_list_count": count}
    if options.export_toml:
        raw, record = _read(options.export_toml)
        config = tomllib.loads(raw)
        preparation = config.get("preparation")
        if not isinstance(preparation, dict) or preparation.get("autotune_effort") != "default":
            issues.append('expected preparation.autotune_effort = "default"')
        for label, tokens in commands:
            path = command_option(tokens, "--config")
            if not path or Path(path).resolve() != options.export_toml.resolve():
                issues.append(f"{label}: --config must match --export-toml")
            if command_option(tokens, "--autotune-effort") not in (None, "default"):
                issues.append(f"{label}: command overrides default autotune effort")
        paths = {}
        table = config.get("paths")
        for key in ("kernel_cache", "core_cache", "hub_cache", "export_staging", "prefix_cache"):
            value = table.get(key) if isinstance(table, dict) else None
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"missing or invalid paths.{key}")
            paths[key] = Path(value).resolve()
        if options.run_dir and any(paths[key].parent != options.run_dir.resolve()
                                   for key in ("export_staging", "prefix_cache")):
            issues.append("staging and prefix cache must be direct children of the run directory")
        for key, source in (("kernel_cache", options.kernel_cache_source), ("core_cache", options.core_cache_source)):
            if source and paths[key] == source.resolve():
                issues.append(f"{key} points directly at source cache")
        evidence["toml"] = {**record, "paths": {key: str(path) for key, path in paths.items()}}
        if options.check_caches:
            if any(value != selectors[0] for value in selectors):
                raise ValueError("all commands must have the same --graph-allow-list for one cache check")
            evidence["caches"] = _caches(paths, options.cache_model, selectors[0] is not None,
                                         options.expected_cache_ref, issues)
    if options.forwards:
        evidence["forwards"] = _forwards(options.forwards, options.forward_manifest, issues)
    return {"status": "fail" if issues else "pass", "issues": sorted(issues), **evidence}

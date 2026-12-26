# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Explicit export-kit inputs audit for DeepSeek-V4.1-Flash packages.

See Ember tools/export-kit/preflight.py (Apache-2.0) and the cache layout in
1190-unified-export-kit.md. Never discover an input path from a replay command.
"""

import errno
import hashlib
import os
from pathlib import Path
import re
import stat
import tomllib


MAX_NAMES = 65536
MAX_BYTES = 4 << 20


def _file_identity(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _read(path):
    try:
        entry_before = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{path}: cannot open: {exc}") from exc
    if stat.S_ISREG(entry_before.st_mode):
        symlink_entry = False
        target_before = entry_before
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
    elif stat.S_ISLNK(entry_before.st_mode):
        symlink_entry = True
        try:
            target_before = os.stat(path)
        except OSError as exc:
            raise ValueError(f"{path}: cannot open: {exc}") from exc
        if not stat.S_ISREG(target_before.st_mode):
            raise ValueError(f"{path}: expected a regular file")
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    else:
        raise ValueError(f"{path}: expected a regular file")
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if not symlink_entry and exc.errno == getattr(errno, "ELOOP", None):
            raise ValueError(f"{path}: changed while reading: {exc}") from exc
        raise ValueError(f"{path}: cannot open: {exc}") from exc
    entry_identity = _file_identity(entry_before)
    target_identity = _file_identity(target_before)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{path}: expected a regular file")
        if _file_identity(before) != target_identity:
            raise ValueError(f"{path}: changed while reading")
        if before.st_size > MAX_BYTES:
            raise ValueError(f"{path}: exceeds {MAX_BYTES} bytes")
        chunks = []
        total = 0
        while True:
            chunk = os.read(fd, min(1 << 20, MAX_BYTES + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > MAX_BYTES:
                raise ValueError(f"{path}: exceeds {MAX_BYTES} bytes")
        after = os.fstat(fd)
    finally:
        os.close(fd)
    data = b"".join(chunks)
    if len(data) != before.st_size or _file_identity(after) != target_identity:
        raise ValueError(f"{path}: changed while reading")
    try:
        target_after = os.stat(path)
    except OSError as exc:
        raise ValueError(f"{path}: changed while reading: {exc}") from exc
    if not stat.S_ISREG(target_after.st_mode) or _file_identity(target_after) != target_identity:
        raise ValueError(f"{path}: changed while reading")
    try:
        entry_after = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{path}: changed while reading: {exc}") from exc
    if symlink_entry:
        if not stat.S_ISLNK(entry_after.st_mode) or _file_identity(entry_after) != entry_identity:
            raise ValueError(f"{path}: changed while reading")
        try:
            target_final = os.stat(path)
        except OSError as exc:
            raise ValueError(f"{path}: changed while reading: {exc}") from exc
        if not stat.S_ISREG(target_final.st_mode) or _file_identity(target_final) != target_identity:
            raise ValueError(f"{path}: changed while reading")
    elif not stat.S_ISREG(entry_after.st_mode) or _file_identity(entry_after) != entry_identity:
        raise ValueError(f"{path}: changed while reading")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: invalid UTF-8: {exc}") from exc
    return text, {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}


def _forward_identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _hash_forward(path):
    """Hash one staging forward from a bounded, non-blocking, stable snapshot."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"cannot open forward {path}: {exc}") from exc
    digest = hashlib.sha256()
    total = 0
    try:
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                raise ValueError(f"forward {path} is not a regular file")
            remaining = before.st_size + 1
            while remaining > 0:
                chunk = os.read(fd, min(remaining, 1 << 20))
                if not chunk:
                    break
                digest.update(chunk)
                total += len(chunk)
                remaining -= len(chunk)
            after = os.fstat(fd)
        except OSError as exc:
            raise ValueError(f"cannot read forward {path}: {exc}") from exc
    finally:
        os.close(fd)
    if total != before.st_size or _forward_identity(before) != _forward_identity(after):
        raise ValueError(f"forward {path} changed while reading")
    try:
        current = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"forward {path} changed while reading: {exc}") from exc
    if (
        not stat.S_ISREG(current.st_mode)
        or _forward_identity(current) != _forward_identity(before)
    ):
        raise ValueError(f"forward {path} changed while reading")
    return digest.hexdigest()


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
            elif not (path.is_dir() or path.is_file()):
                issues.append(f"unexpected non-regular staging artifact: {path}")
            elif name.endswith(".bin"):
                if path.is_file() and not path.stat().st_size:
                    issues.append(f"empty forward: {name}")
                if path.parent != root or not path.is_file() or name not in expected:
                    issues.append(f"unexpected forward: {path}")
                    continue
                found.add(name)
                try:
                    digest = _hash_forward(path)
                except ValueError as exc:
                    issues.append(f"invalid forward: {name}: {exc}")
                else:
                    if digest != expected[name]:
                        issues.append(f"forward digest mismatch: {name}")
    for name in sorted(expected.keys() - found):
        issues.append(f"missing forward: {name}")
    return {"root": str(root), "count": len(found), "manifest": record, "has_guards": (root / "guards").is_dir()}


def _cache_ref(value):
    if not value or value in (".", "..") or re.search(r"[\s\x00-\x1f\x7f/\\]", value):
        raise ValueError("invalid core cache reference")
    return value


def _symlink_component(root, parts):
    path = root
    for part in parts:
        path /= part
        if path.is_symlink():
            return path
    return None


def _cache_entry(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return "missing", None
    except OSError:
        return "invalid", None
    if stat.S_ISLNK(info.st_mode):
        return "symlink", info
    if stat.S_ISREG(info.st_mode):
        return "regular", info
    return "non-regular", info


def _caches(paths, model, subset, expected_ref, issues):
    preparation = paths["kernel_cache"] / "b12x/preparation"
    if (_symlink_component(paths["kernel_cache"], ("b12x", "preparation")) is not None
            or not preparation.is_dir()):
        raise ValueError(f"kernel preparation cache must be a real directory without symlinks: {preparation}")
    warm = False
    for file in sorted(preparation.iterdir()):
        kind, info = _cache_entry(file)
        if kind == "symlink":
            issues.append(f"unexpected symlink in kernel preparation cache: {file.name}")
            continue
        if kind == "non-regular":
            if file.name.endswith((".json", ".sqlite3", "-wal", "-shm")):
                issues.append(f"non-regular kernel preparation artifact: {file.name}")
            continue
        if kind != "regular":
            continue
        if file.name.endswith(".progress.sqlite3"):
            wal = file.with_name(file.name + "-wal")
            shm = file.with_name(file.name + "-shm")
            wal_kind, _ = _cache_entry(wal)
            shm_kind, _ = _cache_entry(shm)
            if "symlink" in (wal_kind, shm_kind) or "non-regular" in (wal_kind, shm_kind):
                issues.append(f"non-regular or symlinked WAL/SHM companion: {file.name}")
            elif not info.st_size or (wal_kind == "regular") != (shm_kind == "regular"):
                issues.append(f"empty database or incomplete WAL/SHM pair: {file.name}")
            else:
                warm = True
        elif file.suffix == ".json" and info.st_size:
            warm = True
    if not warm:
        issues.append(f"no preparation artifacts in {preparation}")
    core_root = paths["core_cache"]
    core = core_root / "graph-subsets" if subset else core_root
    core_parts = ("graph-subsets",) if subset else ()
    ref = None
    if model is not None:
        repo = model.partition("@")[0]
        if any(part in ("", ".", "..") for part in repo.split("/")) or re.search(r"[\s\x00-\x1f\x7f\\]", repo):
            raise ValueError("expected a model repository")
        key = repo.replace("/", "_2F")
        ref_symlink = _symlink_component(core_root, core_parts + ("refs", key))
        if ref_symlink is not None:
            raise ValueError(f"core cache reference path must not contain symlinks: {ref_symlink}")
        ref_path = core / "refs" / key
        ref_kind, _ = _cache_entry(ref_path)
        if ref_kind not in ("regular", "missing"):
            raise ValueError(f"core cache reference must be a regular file: {ref_path}")
        ref = _cache_ref(_read(ref_path)[0].strip())
        if expected_ref is not None and ref != _cache_ref(expected_ref):
            issues.append("core cache reference differs from --expected-cache-ref")
        carrier_parts = ("models", key, ref, "model.safetensors")
        carrier_symlink = _symlink_component(core_root, core_parts + carrier_parts)
        carrier = core.joinpath(*carrier_parts)
        carrier_kind, carrier_info = _cache_entry(carrier)
        if carrier_symlink is not None or carrier_kind in ("symlink", "non-regular"):
            issues.append(f"core cache carrier must be a regular file without symlinks: {carrier}")
        elif carrier_kind != "regular" or not carrier_info.st_size:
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

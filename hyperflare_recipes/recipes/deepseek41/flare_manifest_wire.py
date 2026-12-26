# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Project one deployment's scoped parameters from the packed manifest.

Minimal Flare manifest wire reader matching Ember's payload2/schema.rs and
payload2/tests/unserved/dual_mode_boundary.rs define the envelope path;
preparation.rs consumes the typed values. This is not signature verification.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct


def _varint(data, pos):
    value = 0
    for shift in range(0, 70, 7):
        if pos == len(data):
            raise ValueError("truncated manifest varint")
        byte = data[pos]
        pos += 1
        if shift == 63 and byte > 1:
            raise ValueError("manifest varint exceeds uint64")
        value |= (byte & 127) << shift
        if byte < 128:
            # Canonical protobuf varints use the fewest seven-bit groups: a
            # multi-byte encoding whose final byte is zero is overlong.
            if byte == 0 and shift:
                raise ValueError("non-canonical manifest varint")
            return value, pos


def _fields(data):
    # Keep length-delimited records as views, including unrelated graph data.
    pos = 0
    while pos < len(data):
        key, pos = _varint(data, pos)
        number, wire = divmod(key, 8)
        if not 0 < number < 1 << 29:
            raise ValueError("invalid manifest field number")
        if wire == 0:
            value, pos = _varint(data, pos)
        else:
            if wire == 2:
                size, pos = _varint(data, pos)
            elif wire in (1, 5):
                size = 8 if wire == 1 else 4
            else:
                raise ValueError(f"unsupported manifest wire type {wire}")
            end = pos + size
            if end > len(data):
                raise ValueError(f"truncated manifest field {number}")
            value = data[pos:end]
            pos = end
        yield number, wire, value


def _record(data, schema, *, strict=False, optional=(), repeated=()):
    record = {key: [] for key in repeated}
    for number, wire, value in _fields(data):
        if number not in schema and not strict:
            continue
        if schema.get(number) != wire or (number in record and number not in repeated):
            raise ValueError(f"invalid or repeated manifest field {number}")
        if number in repeated:
            record[number].append(value)
        else:
            record[number] = value
    missing = (schema.keys() - record.keys()).difference(optional)
    if missing:
        raise ValueError(f"missing manifest fields {sorted(missing)}")
    return record


def check_body_records(manifest, check_frame, limit):
    """Check signed child framing without interpreting compressed contents.

    Each signed child must carry exactly one of its inline body field or its
    external body-reference field, including when an inline body is present
    with zero length.
    """
    deployments = set()
    ranks = set()
    decoded = stored = external = 0
    for number, wire, data in _fields(memoryview(manifest)):
        if number not in (6, 7):
            continue
        if wire != 2:
            raise ValueError("signed child must be a message")
        rank = number == 7
        body = 3 if rank else 2
        schema = {1: 0, 2: 0, 3: 2, 4: 2, 5: 2} if rank else {1: 0, 2: 2, 3: 2, 4: 2}
        child = _record(data, schema, strict=True, optional=schema)
        deployment = child.get(1, 0)
        index = child.get(2, 0) if rank else 0
        if max(deployment, index) >= 1 << 32:
            raise ValueError("signed body index exceeds uint32")
        seen = ranks if rank else deployments
        key = (deployment, index) if rank else deployment
        if key in seen:
            raise ValueError("duplicate signed body index")
        seen.add(key)
        inline = child.get(body)
        reference = child.get(body + 2)
        has_inline = body in child
        has_reference = body + 2 in child
        if has_inline == has_reference or (has_inline and not inline):
            raise ValueError("expected exactly one inline or external body")
        if has_inline:
            decoded += len(inline)
        else:
            record = _record(reference, {1: 2, 2: 0, 3: 0}, strict=True)
            digest, size, length = record[1], record[2], record[3]
            if len(digest) != 32 or not 1 <= size <= limit or not 1 <= length <= limit:
                raise ValueError("invalid external body digest or length")
            decoded += length
            stored += size
            external += 1
        if decoded > 1 << 30:
            raise ValueError("aggregate decoded body size exceeds 1 GiB")
        if not has_inline:
            check_frame(digest.hex(), size)
    if not deployments or any(dep not in deployments for dep, _ in ranks):
        raise ValueError("missing signed deployment")
    return {"deployments": len(deployments), "ranks": len(ranks), "external": external,
            "stored_external_bytes": stored, "declared_decoded_bytes": decoded}


def _text(data):
    return str(data, "utf-8")


def _label(data, limit, kind):
    if not 0 < len(data) <= limit:
        raise ValueError(f"invalid {kind} length")
    text = _text(data)
    if re.search(r"[\x00-\x1f\x7f-\x9f]", text):
        raise ValueError(f"control character in {kind}")
    return text


def location_counts(raw, header, *, companions=None):
    """Check Ember payload2/parse.rs LocationSet rules."""
    seen = set()
    external = 0
    version = None
    for field, wire, data in _fields(memoryview(raw)):
        if field == 1 and wire == 0 and version is None:
            version = data
        elif field == 3 and wire == 2:
            _label(data, 128, "deployment hint")
        elif field == 2 and wire == 2:
            entry = _record(data, {1: 2, 2: 2, 3: 2}, optional=(2,), strict=True)
            identifier = entry[1]
            if len(identifier) != 32 or identifier in seen:
                raise ValueError("invalid or duplicate payload ID")
            seen.add(identifier)
            tensor = _label(entry[3], 512, "tensor name")
            file = entry.get(2)
            if file:
                if len(file) > 512:
                    raise ValueError("location path exceeds 512 bytes")
                parts = _text(file).split("/")
                if len(parts) > 16 or any(
                    part in (".", "..") or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", part)
                    for part in parts
                ):
                    raise ValueError("invalid companion path")
                if companions is not None:
                    companions.setdefault(tuple(parts), set()).add(tensor)
                external += 1
            elif tensor not in header or tensor == "__metadata__":
                raise ValueError(f"missing primary tensor {tensor!r}")
            elif companions is not None:
                start, end = header[tensor]["data_offsets"]
                if start == end:
                    raise ValueError(f"empty primary tensor {tensor!r}")
        else:
            raise ValueError(f"unexpected location set field {field}")
    if version != 2 or not seen:
        raise ValueError("expected a nonempty version 2 location set")
    return {"primary": len(seen) - external, "external": external}


def _value(data, depth=0):
    if depth > 32:
        raise ValueError("preparation list nesting exceeds 32")
    fields = _fields(data)
    first = next(fields, None)
    if first is None or next(fields, None) is not None:
        raise ValueError("expected exactly one PreparationValue variant")
    tag, wire, value = first
    if wire == 0:
        if tag == 1 and value in (0, 1):
            return {"bool_value": bool(value)}
        if tag == 2:
            return {"int_value": value if value < 1 << 63 else value - (1 << 64)}
        if tag == 3:
            return {"uint_value": value}
    if tag == 4 and wire == 5:
        number, = struct.unpack("<f", value)
        if math.isfinite(number):
            return {"float_value": number}
    if tag == 5 and wire == 2:
        return {"string_value": _text(value)}
    if tag == 6 and wire == 2:
        items = []
        for field, kind, item in _fields(value):
            if (field, kind) != (1, 2) or len(items) >= 65536:
                raise ValueError("invalid or oversized preparation list")
            items.append(_value(item, depth + 1))
        return {"list_value": {"values": items}}
    raise ValueError(f"invalid PreparationValue tag {tag} or wire type {wire}")


def _parameters(preparation):
    entries = []
    seen = set()
    for field, wire, data in _fields(preparation):
        if field != 8:
            continue
        if wire != 2:
            raise ValueError("expected preparation parameter message")
        parameter = _record(data, {1: 2, 2: 0, 3: 2}, strict=True)
        key = _text(parameter[1])
        if not key.strip() or key in seen or not 1 <= parameter[2] <= 4:
            raise ValueError(f"empty, duplicate or unscoped preparation key {key!r}")
        seen.add(key)
        entries.append({"key": key, "scope": parameter[2], "value": _value(parameter[3])})
    if not entries:
        raise ValueError("selected deployment has no preparation parameters")
    return entries


def _envelope(manifest):
    envelope = _record(memoryview(manifest), {1: 0, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 2}, repeated=(6, 7))
    if envelope[1] != 2 or len(envelope[2]) != 32 or len(envelope[3]) != 32 or len(envelope[5]) != 64:
        raise ValueError("invalid payload2 envelope version, identity or signature length")
    package = _record(envelope[4], {1: 0, 2: 2, 10: 2}, repeated=(10,))
    if package[1] != 2 or package[2] != envelope[2] or len(package[10]) != len(envelope[6]):
        raise ValueError("package body version, identity or deployment count mismatch")
    ranks = {}
    for raw in envelope[7]:
        rank = _record(raw, {1: 0, 2: 0, 3: 2, 4: 2}, optional=(1, 2), strict=True)
        index, number = rank.get(1, 0), rank.get(2, 0)
        key = index, number
        if key in ranks or len(rank[4]) != 64 or index >= len(envelope[6]):
            raise ValueError("duplicate or invalid signed rank")
        body = _record(rank[3], {1: 0, 2: 2}, optional=(1,))
        if body.get(1, 0) != number:
            raise ValueError("rank body number mismatch")
        ranks[key] = body[2], hashlib.sha256(rank[3]).digest()
    return envelope[6], package[10], ranks


def _check_commitments(index, body, commitment, ranks):
    deployment = _record(body, {1: 2, 3: 0, 9: 2}, optional=(3,), repeated=(9,))
    parent = _record(commitment, {1: 2, 2: 2})
    if deployment[1] != parent[1] or hashlib.sha256(body).digest() != parent[2]:
        raise ValueError("deployment differs from package commitment")
    count = len(deployment[9])
    if not count or deployment.get(3, 0) not in (0, count):
        raise ValueError("missing ranks or wrong deployment width")
    for raw in deployment[9]:
        child = _record(raw, {1: 0, 2: 2}, optional=(1,))
        number = child.get(1, 0)
        if number >= count or ranks.pop((index, number), None) != (deployment[1], child[2]):
            raise ValueError("missing or mismatched rank commitment")
    return _text(deployment[1])


def project_preparation(manifest: bytes, deployment_id: str | None = None) -> dict:
    """Select by exact deployment ID, or require a single deployment."""
    selected = None
    seen = set()
    indices = set()
    deployments, commitments, ranks = _envelope(manifest)
    for data in deployments:
        deployment = _record(data, {1: 0, 2: 2, 3: 2}, optional=(1,), strict=True)
        if len(deployment[3]) != 64:
            raise ValueError("invalid deployment signature length")
        index = deployment.get(1, 0)
        if index in indices or index >= len(commitments):
            raise ValueError(f"duplicate or invalid deployment index {index}")
        indices.add(index)
        body = deployment[2]
        name = _check_commitments(index, body, commitments[index], ranks)
        if not name.strip() or name in seen:
            raise ValueError(f"empty or duplicate deployment ID {name!r}")
        seen.add(name)
        if deployment_id is None or name == deployment_id:
            if selected is not None:
                raise ValueError("multiple deployments: specify --deployment-id")
            selected = name, index, body
    if selected is None:
        raise ValueError("no matching deployment")
    if ranks:
        raise ValueError("signed ranks without deployment commitments")
    name, index, body = selected
    preparation = _record(body, {10: 2})[10]
    return {"deployment_id": name, "deployment_index": index, "parameters": _parameters(preparation)}

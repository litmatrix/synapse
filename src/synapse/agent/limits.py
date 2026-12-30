"""Bounded pagination cursor and truncation helpers."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from collections.abc import Mapping
from typing import Any

from synapse.agent.errors import AgentError


def filter_hash(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def encode_cursor(
    *, tool: str, key: list[Any] | tuple[Any, ...], filters: Mapping[str, Any]
) -> str:
    payload = {
        "v": 1,
        "tool": tool,
        "key": list(key),
        "f": filter_hash(filters),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_cursor(cursor: str | None, *, tool: str, filters: Mapping[str, Any]) -> list[Any] | None:
    if cursor is None or cursor == "":
        return None
    if len(cursor) > 512:
        raise AgentError("invalid_cursor", "cursor is too long")
    padded = cursor + "=" * (-len(cursor) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        payload = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, binascii.Error, json.JSONDecodeError) as exc:
        raise AgentError("invalid_cursor", "cursor is malformed") from exc
    if not isinstance(payload, dict) or payload.get("v") != 1:
        raise AgentError("invalid_cursor", "cursor version is unsupported")
    if payload.get("tool") != tool or payload.get("f") != filter_hash(filters):
        raise AgentError("invalid_cursor", "cursor does not match this query")
    key = payload.get("key")
    if not isinstance(key, list):
        raise AgentError("invalid_cursor", "cursor key is malformed")
    return key


def truncate_text(value: str, max_chars: int) -> tuple[str, bool]:
    if len(value) <= max_chars:
        return value, False
    if max_chars <= 3:
        return value[:max_chars], True
    return value[: max_chars - 3] + "...", True

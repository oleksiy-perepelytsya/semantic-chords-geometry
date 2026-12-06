"""Canonical serialisation, normalisation, and structural IDs."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from typing import Any


def canonical_json(value: Any) -> bytes:
    """Return the canonical UTF-8 JSON bytes used by every ID."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def H(namespace: str, value: Any) -> str:
    """Content-address a value inside a namespace."""
    digest = hashlib.sha256(
        namespace.encode("utf-8") + b"\0" + canonical_json(value)
    ).hexdigest()
    return f"sha256:{digest}"


def normalize_term(text: str) -> str:
    """NFKC -> casefold -> trim -> collapse whitespace."""
    normalized = unicodedata.normalize("NFKC", text).casefold().strip()
    return " ".join(normalized.split())


def term_id(norm: str) -> str:
    return H("term", norm)


def cm_id(norm_terms: list[str] | tuple[str, ...], *, derived: bool = False) -> str:
    namespace = "cm-derived" if derived else "cm"
    return H(namespace, sorted(norm_terms))


def chord_id(
    cm1: str,
    bridge: str,
    cm2: str,
    tension: dict[str, str | None],
) -> str:
    return H("chord", [cm1, bridge, cm2, [tension["cm1"], tension["cm2"]]])


def attestation_id(
    *,
    file_sha: str,
    source_line: int,
    cm1: str,
    bridge: str,
    cm2: str,
    tension: dict[str, str | None],
    tension_status: str,
    source_mb_id: str | None,
    source_level: int | None,
) -> str:
    return H(
        "att",
        [
            file_sha,
            source_line,
            cm1,
            bridge,
            cm2,
            [tension["cm1"], tension["cm2"]],
            tension_status,
            source_mb_id,
            source_level,
        ],
    )

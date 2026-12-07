"""Canonical serialisation, normalisation, and structural IDs."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from typing import Any, Sequence

#: Structural version of the recursive ordered-three composition.  It versions
#: the *meaning* of a meta-chord, not the vector algorithm.
META_COMPOSITION = "ordered3-v1"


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


# --- Recursive meta-chord identity (plan §4.2, §4.4) -----------------------
#
# A meta-chord is an ordered three-relation composition.  Its content identity
# binds the ordered child references and the parent's own two tension labels.
# ``shape_id`` describes only the ordered pattern of base/recursive children so
# structurally incompatible tensor spaces can never be compared.


def base_shape_id() -> str:
    """Shape of a base chord: three ordered CM roles."""
    return H("relation-shape", "chord")


def meta_shape_id(child_shape_ids: Sequence[str]) -> str:
    """Shape of a meta-chord from its three ordered child shape ids."""
    if len(child_shape_ids) != 3:
        raise ValueError("meta_shape_id needs exactly three child shape ids")
    return H(
        "relation-shape",
        [META_COMPOSITION, *[str(shape) for shape in child_shape_ids]],
    )


def meta_chord_id(
    cm1: str,
    bridge: str,
    cm2: str,
    tension: dict[str, str | None],
) -> str:
    """Content id for a meta-chord over three ordered child relation ids."""
    return H(
        "meta-chord",
        [
            META_COMPOSITION,
            cm1,
            bridge,
            cm2,
            [tension["cm1"], tension["cm2"]],
        ],
    )


def meta_attestation_id(
    *,
    file_sha: str,
    source_line: int,
    meta_chord: str,
    tension_status: str,
) -> str:
    """Provenance id for one meta-chord proposal in one source file."""
    return H(
        "att-meta",
        [file_sha, source_line, meta_chord, tension_status],
    )

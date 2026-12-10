"""Append model-authored chords to the overlay source file.

Authored chords never touch MongoDB directly.  They are validated with the same
``parse_line`` used by S1 and appended to the authored overlay JSONL, which
``mm.update`` reads as part of the snapshot.  Running ``mm.update`` is a
separate step, so an MCP call stays fast and the graph is always rebuilt by the
normal pipeline (S1-S4).
"""

from __future__ import annotations

import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mm.config import Config
from mm.db import BUILD_TIMEOUT_MS, connect
from mm.ids import chord_id, cm_id, term_id
from mm.ingest import NormalizedRow, parse_line
from mm.writer import (
    READY,
    BuildUnavailableError,
    ServingGate,
    read_state,
)

AUTHORED_AT_KEY = "_authored_at"


class AuthoringError(ValueError):
    """Raised when an authored chord is not a valid canonical row."""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_role_terms(value: Any, name: str) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    raise AuthoringError(f"{name} must be a string or a list of strings.")


def _validate(payload: dict[str, Any]) -> NormalizedRow:
    """Run a candidate row through the S1 parser and return the normalised row."""
    line = json.dumps(payload, ensure_ascii=False)
    record = parse_line(1, line)
    if record.issue is not None:
        raise AuthoringError(
            f"{record.issue.reason}: {record.issue.detail}"
        )
    assert record.row is not None
    return record.row


def build_authored_row(
    *,
    cm1_terms: Any,
    bridge_terms: Any,
    cm2_terms: Any,
    author: str,
    rationale: str | None = None,
    tension: dict[str, Any] | None = None,
    theory_of_mind: str | None = None,
) -> dict[str, Any]:
    """Validate and canonicalise one authored chord row.

    The returned dict is the exact JSON object appended to the overlay: roles
    are NFKC/casefold normalised, sorted, and deduplicated, and tension is
    normalised (missing tension is backfilled with nulls), matching S1.

    ``theory_of_mind`` names the entity (person or model) the chord was
    discussed with, when it is not the author's own thinking.  Omit it for the
    author's own ideas.
    """
    if not isinstance(author, str) or not author.strip():
        raise AuthoringError("author must be a non-empty string.")

    payload: dict[str, Any] = {
        "cm1_terms": _as_role_terms(cm1_terms, "cm1_terms"),
        "bridge_terms": _as_role_terms(bridge_terms, "bridge_terms"),
        "cm2_terms": _as_role_terms(cm2_terms, "cm2_terms"),
        "author": author,
    }
    if rationale is not None:
        payload["rationale"] = rationale
    if tension is not None:
        payload["tension"] = tension
    if theory_of_mind is not None:
        if not isinstance(theory_of_mind, str) or not theory_of_mind.strip():
            raise AuthoringError("theory_of_mind must be a non-empty string.")
        payload["theory_of_mind"] = theory_of_mind

    row = _validate(payload)

    canonical: dict[str, Any] = {
        "cm1_terms": list(row.cm1_terms),
        "bridge_terms": list(row.bridge_terms),
        "cm2_terms": list(row.cm2_terms),
        "tension": {"cm1": row.tension["cm1"], "cm2": row.tension["cm2"]},
        "author": row.author,
    }
    if row.rationale is not None:
        canonical["rationale"] = row.rationale
    if row.theory_of_mind is not None:
        canonical["theory_of_mind"] = row.theory_of_mind
    canonical[AUTHORED_AT_KEY] = _utcnow()
    return canonical


def derived_ids(row: dict[str, Any]) -> dict[str, Any]:
    """Return the ids the pipeline will derive for an authored row."""
    cm1 = cm_id(row["cm1_terms"])
    bridge = cm_id(row["bridge_terms"])
    cm2 = cm_id(row["cm2_terms"])
    tension = {
        "cm1": row["tension"]["cm1"],
        "cm2": row["tension"]["cm2"],
    }
    terms = sorted(
        set(row["cm1_terms"]) | set(row["bridge_terms"]) | set(row["cm2_terms"])
    )
    return {
        "chord": chord_id(cm1, bridge, cm2, tension),
        "cm1": cm1,
        "bridge": bridge,
        "cm2": cm2,
        "terms": {term: term_id(term) for term in terms},
    }


def _identity(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        tuple(row["cm1_terms"]),
        tuple(row["bridge_terms"]),
        tuple(row["cm2_terms"]),
        row["tension"]["cm1"],
        row["tension"]["cm2"],
        row["author"],
        row.get("theory_of_mind"),
    )


def _existing_identities(path: Path) -> set[tuple[Any, ...]]:
    if not path.exists():
        return set()
    identities: set[tuple[Any, ...]] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        try:
            identities.add(_identity(obj))
        except (KeyError, TypeError):
            continue
    return identities


def authored_path(config: Config) -> Path:
    if config.authored_path is None:
        raise AuthoringError(
            "no authored overlay is configured; set config.source.authored_path "
            "or MODEL_MEMORY_AUTHORED"
        )
    return config.authored_path


def _assert_serving_admits(config: Config) -> None:
    """Refuse an overlay append while the graph is not ready.

    Best effort: if the build document is unreachable, the OS admission gate in
    :class:`ServingGate` still applies.  If it is reachable and the graph is not
    ready (e.g. after a crashed writer), the append fails closed.
    """
    try:
        client = connect(config.mongo.uri, timeout_ms=BUILD_TIMEOUT_MS)
    except Exception:  # pragma: no cover - environment dependent
        return
    try:
        meta = client[config.mongo.database][config.mongo.meta]
        state = read_state(meta)
        if state.state != READY:
            raise BuildUnavailableError(
                f"build_unavailable: graph state is {state.state!r}; "
                "refusing to append"
            )
    finally:
        client.close()


def append_authored_row(
    config: Config, row: dict[str, Any]
) -> dict[str, Any]:
    """Append one canonical authored row under an exclusive file lock.

    Returns the overlay path, the 1-based line the row occupies, whether an
    identical row (same roles, tension, and author) already existed, and the
    ids the pipeline will derive.
    """
    path = authored_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False)
    lock_path = path.with_name(path.name + ".lock")
    _assert_serving_admits(config)

    with ServingGate(config).request():
        with lock_path.open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                duplicate = _identity(row) in _existing_identities(path)
                if not duplicate:
                    with path.open("a", encoding="utf-8") as handle:
                        handle.write(line + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                line_number = sum(
                    1
                    for raw in path.read_text(encoding="utf-8").splitlines()
                    if raw.strip()
                )
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    return {
        "authored_path": str(path),
        "line": line_number,
        "duplicate": duplicate,
        "row": row,
        "ids": derived_ids(row),
    }

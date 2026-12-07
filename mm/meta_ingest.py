"""P4: meta-chord ingestion (plan §8).

Reads a legacy (Nemotron) or canonical meta-chord file, validates each row,
resolves children by exact id, recomputes parent identity/shape/depth/level,
builds both vector channels in dependency order, and publishes immutably under
the writer/serving gate.  Nothing is published until the whole batch validates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pymongo import UpdateOne
from pymongo.errors import PyMongoError

from mm.config import Config, load_config
from mm.db import BUILD_TIMEOUT_MS, connect, retry_mongo
from mm.ids import (
    H,
    base_shape_id,
    chord_id,
    cm_id,
    meta_attestation_id,
    meta_chord_id,
    normalize_term,
)
from mm.ingest import VALID_TENSION
from mm.meta_chords import (
    meta_channels,
    meta_relation_fields,
    tension_key,
)
from mm.migrate_v2 import resolve_geometry_context
from mm.vectors import VECTOR_SUBTYPE, unpack_vec
from mm.writer import GraphStateStore, assert_schema, writer_session

BUILD_ID = "build"
LEGACY_TRIPLE = ("cm1_chord_id", "bridge_chord_id", "cm2_chord_id")
ROLE_TERMS = ("cm1_terms", "bridge_terms", "cm2_terms")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class MetaCandidate:
    source_line: int
    cm1: str
    bridge: str
    cm2: str
    tension: dict[str, str | None]
    tension_status: str
    snapshots: dict[str, dict[str, Any]]
    author: str | None = None
    grounding_probes: tuple[str, ...] = ()
    prompt_version: str | None = None
    prompt_revision: str | None = None
    source_run_id: str | None = None
    source_cycle: int | None = None


@dataclass(frozen=True)
class ParsedRow:
    source_line: int
    kind: str  # candidate | generation_error | malformed
    candidate: MetaCandidate | None
    reason: str | None = None
    raw: dict[str, Any] | None = None


@dataclass
class RowOutcome:
    source_line: int
    status: str
    reason: str | None = None
    parent_id: str | None = None
    detail: str | None = None


def _split_lines(data: bytes) -> list[bytes]:
    raw = data.split(b"\n")
    if raw and raw[-1] == b"":
        raw.pop()
    return [line[:-1] if line.endswith(b"\r") else line for line in raw]


def _valid_id(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("sha256:") and len(value) == 71


def _parse_meta_tension(
    obj: dict[str, Any],
) -> tuple[dict[str, str | None] | None, str, str | None]:
    raw = obj.get("tension")
    if raw is None:
        return {"cm1": None, "cm2": None}, "missing_backfilled", None
    if not isinstance(raw, dict):
        return None, "", "tension is not an object"
    state: dict[str, str | None] = {}
    for axis in ("cm1", "cm2"):
        if axis not in raw:
            return None, "", f"tension.{axis} missing"
        value = raw[axis]
        if value not in VALID_TENSION:
            return None, "", f"tension.{axis} invalid"
        state[axis] = value
    return state, "explicit", None


def parse_meta_line(line_no: int, raw: bytes) -> ParsedRow:
    try:
        line = raw.decode("utf-8")
    except UnicodeDecodeError:
        return ParsedRow(line_no, "malformed", None, "decode_error")
    if not line.strip():
        return ParsedRow(line_no, "malformed", None, "blank_line")
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return ParsedRow(line_no, "malformed", None, "invalid_json")
    if not isinstance(obj, dict):
        return ParsedRow(line_no, "malformed", None, "not_object")
    if "_error" in obj:
        return ParsedRow(
            line_no, "generation_error", None, str(obj.get("_error"))[:200], obj
        )
    if not all(isinstance(obj.get(key), str) for key in LEGACY_TRIPLE):
        return ParsedRow(line_no, "malformed", None, "invalid_reference")
    tension, tension_status, error = _parse_meta_tension(obj)
    if error is not None:
        return ParsedRow(line_no, "malformed", None, "invalid_tension")
    snapshots = obj.get("chords_by_id")
    if not isinstance(snapshots, dict):
        return ParsedRow(line_no, "malformed", None, "invalid_reference")
    probes_raw = obj.get("grounding_probes")
    probes = (
        tuple(p for p in probes_raw if isinstance(p, str))
        if isinstance(probes_raw, list)
        else ()
    )
    candidate = MetaCandidate(
        source_line=line_no,
        cm1=obj["cm1_chord_id"],
        bridge=obj["bridge_chord_id"],
        cm2=obj["cm2_chord_id"],
        tension=tension,  # type: ignore[arg-type]
        tension_status=tension_status,
        snapshots=snapshots,
        author=obj.get("author") if isinstance(obj.get("author"), str) else None,
        grounding_probes=probes,
        prompt_version=obj.get("_prompt_version"),
        prompt_revision=obj.get("_prompt_revision"),
        source_run_id=obj.get("source_run_id"),
        source_cycle=obj.get("_cycle") if isinstance(obj.get("_cycle"), int) else None,
    )
    return ParsedRow(line_no, "candidate", candidate, None, obj)


def _snapshot_child_id(snapshot: dict[str, Any]) -> str:
    roles: list[list[str]] = []
    for role in ROLE_TERMS:
        terms = snapshot.get(role)
        if not isinstance(terms, list) or not terms:
            raise ValueError(role)
        norms = sorted(
            {normalize_term(t) for t in terms if isinstance(t, str)}
        )
        if not norms or any(not norm for norm in norms):
            raise ValueError(role)
        roles.append(norms)
    tension = snapshot.get("tension")
    if not isinstance(tension, dict):
        raise ValueError("tension")
    state = {"cm1": tension.get("cm1"), "cm2": tension.get("cm2")}
    if state["cm1"] not in VALID_TENSION or state["cm2"] not in VALID_TENSION:
        raise ValueError("tension")
    return chord_id(cm_id(roles[0]), cm_id(roles[1]), cm_id(roles[2]), state)


def _unit(blob: Any, m: int) -> np.ndarray | None:
    if blob is None or getattr(blob, "subtype", None) != VECTOR_SUBTYPE:
        return None
    vector = unpack_vec(blob, m)
    return vector if np.isfinite(vector).all() else None


def _resolve_children(
    nodes: Any,
    candidate: MetaCandidate,
    staged: dict[str, dict[str, Any]],
    dim: int,
    m: int,
) -> tuple[list[np.ndarray | None], list[np.ndarray | None], list[str], str | None]:
    units: list[np.ndarray | None] = []
    tension_units: list[np.ndarray | None] = []
    shapes: list[str] = []
    for child_id in (candidate.cm1, candidate.bridge, candidate.cm2):
        snapshot = candidate.snapshots.get(child_id)
        if not isinstance(snapshot, dict):
            return [], [], [], "child_snapshot_mismatch"
        try:
            recomputed = _snapshot_child_id(snapshot)
        except ValueError:
            return [], [], [], "child_snapshot_mismatch"
        if recomputed != child_id:
            return [], [], [], "child_snapshot_mismatch"
        if child_id in staged:
            node = staged[child_id]
            units.append(node["unit"])
            tension_units.append(node["tension_unit"])
            shapes.append(node["shape_id"])
            continue
        doc = nodes.find_one(
            {"_id": child_id},
            {
                "node_type": 1,
                "sketch": 1,
                "sketch_tension": 1,
                "shape_id": 1,
            },
        )
        if doc is None:
            return [], [], [], "missing_child"
        if doc.get("node_type") != "chord":
            return [], [], [], "wrong_child_type"
        units.append(_unit(doc.get("sketch"), m))
        tension_units.append(_unit(doc.get("sketch_tension"), m))
        shapes.append(doc.get("shape_id") or base_shape_id())
    return units, tension_units, shapes, None


def _meta_attestation_document(
    candidate: MetaCandidate, parent_id: str, file_sha: str
) -> dict[str, Any]:
    return {
        "_id": meta_attestation_id(
            file_sha=file_sha,
            source_line=candidate.source_line,
            meta_chord=parent_id,
            tension_status=candidate.tension_status,
        ),
        "object_id": parent_id,
        "object_type": "meta_chord",
        "file_sha": file_sha,
        "source_line": candidate.source_line,
        "tension_status": candidate.tension_status,
        "author": candidate.author,
        "grounding_probes": list(candidate.grounding_probes),
        "theory_of_mind": None,
        "source_run_id": candidate.source_run_id,
        "source_cycle": candidate.source_cycle,
        "prompt_version": candidate.prompt_version,
        "prompt_revision": candidate.prompt_revision,
        "source_row": {
            "cm1_chord_id": candidate.cm1,
            "bridge_chord_id": candidate.bridge,
            "cm2_chord_id": candidate.cm2,
            "tension": candidate.tension,
            "author": candidate.author,
        },
    }


def _quarantine_document(
    file_sha: str, source_line: int, reason: str, detail: str, raw: Any
) -> dict[str, Any]:
    return {
        "_id": H("quarantine-meta", [file_sha, source_line]),
        "file_sha": file_sha,
        "source_line": source_line,
        "reason": reason,
        "detail": detail,
        "raw": raw if isinstance(raw, (str, dict, list, type(None))) else str(raw),
        "created_at": _utcnow(),
    }


def run_meta_import(
    config: Config,
    *,
    path: str | Path,
    apply: bool = False,
    batch_size: int = 500,
) -> dict[str, Any]:
    config.validate_database()
    if not config.is_v2:
        raise RuntimeError(
            "meta ingest requires an mm-v2 configuration (config/mm-v2.json)"
        )
    started = time.perf_counter()
    data = Path(path).read_bytes()
    file_sha = hashlib.sha256(data).hexdigest()
    parsed = [
        parse_meta_line(line_no, raw)
        for line_no, raw in enumerate(_split_lines(data), start=1)
    ]
    dim = int(config.embedding["d"])
    m = int(config.sketch["m"])

    client = connect(config.mongo.uri, timeout_ms=BUILD_TIMEOUT_MS)
    try:
        db = client[config.mongo.database]
        nodes = db[config.mongo.nodes]
        meta = db[config.mongo.meta]
        attestations = db[config.mongo.attestations]
        quarantine = db[config.mongo.quarantine]
        meta_doc = meta.find_one({"_id": BUILD_ID})
        if meta_doc is None:
            raise RuntimeError("bary_meta build document missing; run S0 first")
        assert_schema(config, meta)
        ctx = resolve_geometry_context(config, meta_doc)
        geometry_id = ctx["geometry_id"]

        store = GraphStateStore(config, meta)
        with writer_session(
            config, operation="meta-import", state_store=store, dry_run=not apply
        ):
            outcomes, staged, quarantine_docs = _process(
                config, nodes, geometry_id, parsed, dim, m, file_sha
            )
            counts = Counter(outcome.status for outcome in outcomes)
            if apply:
                _publish(
                    config,
                    nodes,
                    attestations,
                    quarantine,
                    meta,
                    staged,
                    quarantine_docs,
                    batch_size,
                )
                meta.update_one(
                    {"_id": BUILD_ID},
                    {
                        "$set": {
                            "counts.meta_chords": nodes.count_documents(
                                {"node_type": "meta_chord"}
                            ),
                            "migrations.meta_import.last": {
                                "at": _utcnow(),
                                "file_sha": file_sha,
                                "geometry_id": geometry_id,
                                "outcomes": dict(sorted(counts.items())),
                            },
                        }
                    },
                )

        return {
            "ok": True,
            "apply": apply,
            "file_sha": file_sha,
            "rows": len(parsed),
            "outcomes": dict(sorted(counts.items())),
            "published": len(staged),
            "quarantined": len(quarantine_docs),
            "manifest": [outcome.__dict__ for outcome in outcomes],
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        }
    finally:
        client.close()


def _process(
    config: Config,
    nodes: Any,
    geometry_id: str,
    parsed: list[ParsedRow],
    dim: int,
    m: int,
    file_sha: str,
) -> tuple[list[RowOutcome], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    outcomes: list[RowOutcome] = []
    staged: dict[str, dict[str, Any]] = {}
    quarantine_docs: list[dict[str, Any]] = []
    for row in parsed:
        if row.kind == "generation_error":
            outcomes.append(
                RowOutcome(row.source_line, "generation_error", row.reason)
            )
            continue
        if row.kind == "malformed" or row.candidate is None:
            outcomes.append(
                RowOutcome(row.source_line, "malformed", row.reason)
            )
            quarantine_docs.append(
                _quarantine_document(
                    file_sha,
                    row.source_line,
                    row.reason or "malformed",
                    "",
                    row.raw,
                )
            )
            continue
        candidate = row.candidate
        if not all(_valid_id(x) for x in (candidate.cm1, candidate.bridge, candidate.cm2)):
            outcomes.append(
                RowOutcome(row.source_line, "quarantined", "invalid_reference")
            )
            quarantine_docs.append(
                _quarantine_document(
                    file_sha,
                    row.source_line,
                    "invalid_reference",
                    "child id is not a sha256 id",
                    row.raw,
                )
            )
            continue
        units, tension_units, shapes, reason = _resolve_children(
            nodes, candidate, staged, dim, m
        )
        if reason is not None:
            outcomes.append(
                RowOutcome(row.source_line, "quarantined", reason)
            )
            quarantine_docs.append(
                _quarantine_document(
                    file_sha,
                    row.source_line,
                    reason,
                    "child resolution failed",
                    row.raw,
                )
            )
            continue

        parent_id = meta_chord_id(
            candidate.cm1, candidate.bridge, candidate.cm2, candidate.tension
        )
        fields = meta_relation_fields(geometry_id, 1, shapes)
        fields.update(
            meta_channels(config, units, tension_units, candidate.tension)
        )
        fields.update(
            {
                "node_type": "meta_chord",
                "cm1": candidate.cm1,
                "bridge": candidate.bridge,
                "cm2": candidate.cm2,
                "tension": candidate.tension,
                "tension_key": tension_key(candidate.tension),
            }
        )
        att = _meta_attestation_document(candidate, parent_id, file_sha)
        staged[parent_id] = {
            "fields": fields,
            "attestation": att,
            "unit": unpack_vec(fields["sketch"], m) if "sketch" in fields else None,
            "tension_unit": (
                unpack_vec(fields["sketch_tension"], m)
                if "sketch_tension" in fields
                else None
            ),
            "shape_id": fields["shape_id"],
            "depth": fields["depth"],
        }
        outcomes.append(RowOutcome(row.source_line, "accepted", parent_id=parent_id))
    return outcomes, staged, quarantine_docs


def _publish(
    config: Config,
    nodes: Any,
    attestations: Any,
    quarantine: Any,
    meta: Any,
    staged: dict[str, dict[str, Any]],
    quarantine_docs: list[dict[str, Any]],
    batch_size: int,
) -> None:
    node_ops = [
        UpdateOne({"_id": pid}, {"$set": node["fields"]}, upsert=True)
        for pid, node in staged.items()
    ]
    att_ops = [
        UpdateOne(
            {"_id": node["attestation"]["_id"]},
            {"$set": {k: v for k, v in node["attestation"].items() if k != "_id"}},
            upsert=True,
        )
        for node in staged.values()
    ]
    for start in range(0, len(node_ops), batch_size):
        batch = node_ops[start : start + batch_size]
        retry_mongo(
            lambda: nodes.bulk_write(batch, ordered=False),
            label="meta node write",
        )
    for start in range(0, len(att_ops), batch_size):
        batch = att_ops[start : start + batch_size]
        retry_mongo(
            lambda: attestations.bulk_write(batch, ordered=False),
            label="meta attestation write",
        )
    if quarantine_docs:
        for start in range(0, len(quarantine_docs), batch_size):
            batch = quarantine_docs[start : start + batch_size]
            retry_mongo(
                lambda: quarantine.bulk_write(
                    [
                        UpdateOne({"_id": d["_id"]}, {"$set": d}, upsert=True)
                        for d in batch
                    ],
                    ordered=False,
                ),
                label="meta quarantine write",
            )

    # n_attest and theory_of_mind from this object's own attestations.
    for parent_id in staged:
        n = attestations.count_documents({"object_id": parent_id})
        nodes.update_one({"_id": parent_id}, {"$set": {"n_attest": n}})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "ModelMemory P4: validate and import meta-chords. Without --apply "
            "this reports only."
        )
    )
    parser.add_argument("--config", default=None, help="Path to build config JSON.")
    parser.add_argument("--uri", default=None, help="Override MongoDB URI.")
    parser.add_argument("--database", default=None, help="Override database name.")
    parser.add_argument("--source", default=None, help="Override source JSONL path.")
    parser.add_argument(
        "--authored", default=None, help="Override the authored overlay JSONL path."
    )
    parser.add_argument("--file", required=True, help="Meta-chord JSONL input.")
    parser.add_argument(
        "--apply", action="store_true", help="Publish; without it, report only."
    )
    parser.add_argument("--batch-size", type=int, default=500)
    args = parser.parse_args(argv)

    try:
        config = load_config(
            args.config,
            uri=args.uri,
            database=args.database,
            source_path=args.source,
            authored_path=args.authored,
        )
        result = run_meta_import(
            config, path=args.file, apply=args.apply, batch_size=args.batch_size
        )
    except (ValueError, RuntimeError, FileNotFoundError, PyMongoError) as exc:
        print(f"meta_ingest failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
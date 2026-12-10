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
from mm.ingest import SourceIncompleteError, VALID_TENSION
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
    rationale: str | None = None
    theory_of_mind: str | None = None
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


def _parse_canonical_tension(
    obj: dict[str, Any],
) -> tuple[dict[str, str | None] | None, str | None]:
    raw = obj.get("tension")
    if not isinstance(raw, dict) or "cm1" not in raw or "cm2" not in raw:
        return None, "canonical tension requires both axes"
    state: dict[str, str | None] = {}
    for axis in ("cm1", "cm2"):
        if raw[axis] not in VALID_TENSION:
            return None, f"tension.{axis} invalid"
        state[axis] = raw[axis]
    return state, None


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
    if obj.get("node_type") == "meta_chord" and all(
        isinstance(obj.get(key), str) for key in ("cm1_id", "bridge_id", "cm2_id")
    ):
        legacy_values = [obj.get(key) for key in LEGACY_TRIPLE]
        canonical_values = [obj["cm1_id"], obj["bridge_id"], obj["cm2_id"]]
        if any(isinstance(value, str) for value in legacy_values) and any(
            not isinstance(value, str) or value != canonical
            for value, canonical in zip(legacy_values, canonical_values)
        ):
            return ParsedRow(
                line_no, "malformed", None, "conflicting_aliases", obj
            )
        tension, error = _parse_canonical_tension(obj)
        if error is not None:
            return ParsedRow(line_no, "malformed", None, "invalid_tension", obj)
        probes_raw = obj.get("grounding_probes")
        probes = (
            tuple(p for p in probes_raw if isinstance(p, str))
            if isinstance(probes_raw, list)
            else ()
        )
        candidate = MetaCandidate(
            source_line=line_no,
            cm1=canonical_values[0],
            bridge=canonical_values[1],
            cm2=canonical_values[2],
            tension=tension,  # type: ignore[arg-type]
            tension_status="explicit",
            snapshots={},
            author=obj.get("author") if isinstance(obj.get("author"), str) else None,
            rationale=obj.get("rationale")
            if isinstance(obj.get("rationale"), str)
            else None,
            theory_of_mind=obj.get("theory_of_mind")
            if isinstance(obj.get("theory_of_mind"), str)
            else None,
            grounding_probes=probes,
            prompt_version=obj.get("_prompt_version"),
            prompt_revision=obj.get("_prompt_revision"),
            source_run_id=obj.get("source_run_id"),
            source_cycle=obj.get("source_cycle") if isinstance(obj.get("source_cycle"), int) else None,
        )
        return ParsedRow(line_no, "candidate", candidate, None, obj)
    if not all(isinstance(obj.get(key), str) for key in LEGACY_TRIPLE):
        return ParsedRow(line_no, "malformed", None, "invalid_reference")
    # A legacy row that also carries conflicting canonical aliases is malformed.
    canonical_values = [obj.get(key) for key in ("cm1_id", "bridge_id", "cm2_id")]
    if any(isinstance(value, str) for value in canonical_values) and any(
        not isinstance(value, str) or value != obj[legacy]
        for value, legacy in zip(canonical_values, LEGACY_TRIPLE)
    ):
        return ParsedRow(line_no, "malformed", None, "conflicting_aliases", obj)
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
        rationale=obj.get("rationale")
        if isinstance(obj.get("rationale"), str)
        else None,
        theory_of_mind=obj.get("theory_of_mind")
        if isinstance(obj.get("theory_of_mind"), str)
        else None,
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


@dataclass
class ChildInfo:
    id: str
    node_type: str
    shape_id: str
    depth: int
    unit: np.ndarray | None
    tension_unit: np.ndarray | None


def _child_info_from_node(doc: dict[str, Any], m: int) -> ChildInfo:
    return ChildInfo(
        id=doc["_id"],
        node_type=doc.get("node_type", "chord"),
        shape_id=doc.get("shape_id") or base_shape_id(),
        depth=int(doc.get("depth", 0)),
        unit=_unit(doc.get("sketch"), m),
        tension_unit=_unit(doc.get("sketch_tension"), m),
    )


def _child_info_from_staged(node: dict[str, Any]) -> ChildInfo:
    return ChildInfo(
        id=node["id"],
        node_type=node["node_type"],
        shape_id=node["shape_id"],
        depth=node["depth"],
        unit=node["unit"],
        tension_unit=node["tension_unit"],
    )


def _snapshots_reproduce(candidate: MetaCandidate) -> bool:
    for child_id in (candidate.cm1, candidate.bridge, candidate.cm2):
        snapshot = candidate.snapshots.get(child_id)
        if not isinstance(snapshot, dict):
            return False
        try:
            if _snapshot_child_id(snapshot) != child_id:
                return False
        except ValueError:
            return False
    return True


def _resolve_candidate(
    nodes: Any,
    candidate: MetaCandidate,
    staged: dict[str, dict[str, Any]],
    pending_ids: set[str],
    m: int,
) -> tuple[list[ChildInfo] | None, str | None]:
    infos: list[ChildInfo] = []
    for child_id in (candidate.cm1, candidate.bridge, candidate.cm2):
        if child_id in staged:
            infos.append(_child_info_from_staged(staged[child_id]))
            continue
        doc = nodes.find_one(
            {"_id": child_id},
            {
                "_id": 1,
                "node_type": 1,
                "sketch": 1,
                "sketch_tension": 1,
                "shape_id": 1,
                "depth": 1,
            },
        )
        if doc is not None:
            if doc.get("node_type") not in ("chord", "meta_chord"):
                return None, "wrong_child_type"
            infos.append(_child_info_from_node(doc, m))
            continue
        if child_id in pending_ids:
            return None, "unresolved"
        return None, "missing_child"
    return infos, None


def detect_cycles(edges: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    """Return ``(cycle_nodes, dependent_nodes)`` for a symbolic label graph."""

    def reachable(start: str) -> set[str]:
        seen: set[str] = set()
        stack = [start]
        while stack:
            node = stack.pop()
            for nxt in edges.get(node, []):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    cycle_nodes = {node for node in edges if node in reachable(node)}
    dependents: set[str] = set()
    for node in edges:
        if node in cycle_nodes:
            continue
        if reachable(node) & cycle_nodes:
            dependents.add(node)
    return sorted(cycle_nodes), sorted(dependents)


def _unresolved_reason(start: str, edges: dict[str, set[str]]) -> str:
    def reachable(node: str) -> set[str]:
        seen: set[str] = set()
        stack = [node]
        while stack:
            current = stack.pop()
            for nxt in edges.get(current, set()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    reached = reachable(start)
    if start in reached:
        return "cycle"
    for node in reached:
        if node in reachable(node):
            return "cycle"
    return "missing_child"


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
        "rationale": candidate.rationale,
        "grounding_probes": list(candidate.grounding_probes),
        "theory_of_mind": candidate.theory_of_mind,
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
            "rationale": candidate.rationale,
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
    if not data.endswith(b"\n") and parsed:
        last = parsed[-1]
        if last.kind == "malformed" and last.reason in {
            "invalid_json",
            "decode_error",
        }:
            raise SourceIncompleteError(
                f"{path}: last line looks partially written; retry after the "
                "source file is complete"
            )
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
            manifest_by_sha = {
                "file_sha": file_sha,
                "at": _utcnow(),
                "geometry_id": geometry_id,
                "rows": len(parsed),
                "outcomes": [outcome.__dict__ for outcome in outcomes],
            }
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
                            "counts.attestations": attestations.count_documents(
                                {}
                            ),
                            "migrations.meta_import.last": {
                                "at": _utcnow(),
                                "file_sha": file_sha,
                                "geometry_id": geometry_id,
                                "outcomes": dict(sorted(counts.items())),
                            },
                            f"migrations.meta_import.manifests.{file_sha[:12]}": manifest_by_sha,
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

    def quarantine(row: ParsedRow, reason: str, detail: str = "") -> None:
        outcomes.append(RowOutcome(row.source_line, "quarantined", reason))
        quarantine_docs.append(
            _quarantine_document(file_sha, row.source_line, reason, detail, row.raw)
        )

    candidate_rows: list[ParsedRow] = []
    for row in parsed:
        if row.kind == "generation_error":
            outcomes.append(
                RowOutcome(row.source_line, "generation_error", row.reason)
            )
        elif row.kind == "malformed" or row.candidate is None:
            outcomes.append(RowOutcome(row.source_line, "malformed", row.reason))
            quarantine_docs.append(
                _quarantine_document(
                    file_sha, row.source_line, row.reason or "malformed", "", row.raw
                )
            )
        else:
            candidate_rows.append(row)

    # Group by parent id: duplicates share one immutable node.  Snapshot
    # reproduction is validated per row, so a disagreeing duplicate is
    # quarantined rather than masked by a valid sibling with the same id.
    pending: dict[str, list[ParsedRow]] = {}
    for row in candidate_rows:
        candidate = row.candidate
        assert candidate is not None
        if not all(
            _valid_id(x) for x in (candidate.cm1, candidate.bridge, candidate.cm2)
        ):
            quarantine(row, "invalid_reference", "child id is not a sha256 id")
            continue
        if candidate.snapshots and not _snapshots_reproduce(candidate):
            quarantine(row, "child_snapshot_mismatch", "copied child id mismatch")
            continue
        parent_id = meta_chord_id(
            candidate.cm1, candidate.bridge, candidate.cm2, candidate.tension
        )
        pending.setdefault(parent_id, []).append(row)

    pending_ids = set(pending)
    progress = True
    while progress:
        progress = False
        for parent_id, rows in list(pending.items()):
            infos, reason = _resolve_candidate(
                nodes, rows[0].candidate, staged, pending_ids, m
            )
            if reason == "unresolved":
                continue
            if reason is not None:
                for row in rows:
                    quarantine(row, reason, "child resolution failed")
                del pending[parent_id]
                progress = True
                continue
            assert infos is not None
            depth = 1 + max(info.depth for info in infos)
            if depth > config.meta_max_depth:
                for row in rows:
                    quarantine(
                        row,
                        "depth_limit",
                        f"depth {depth} > meta_max_depth {config.meta_max_depth}",
                    )
                del pending[parent_id]
                progress = True
                continue
            candidate = rows[0].candidate
            assert candidate is not None
            fields = meta_relation_fields(
                geometry_id, depth, [info.shape_id for info in infos]
            )
            fields.update(
                meta_channels(
                    config,
                    [info.unit for info in infos],
                    [info.tension_unit for info in infos],
                    candidate.tension,
                )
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
            staged[parent_id] = {
                "id": parent_id,
                "node_type": "meta_chord",
                "fields": fields,
                "attestations": [
                    _meta_attestation_document(row.candidate, parent_id, file_sha)
                    for row in rows
                ],
                "unit": unpack_vec(fields["sketch"], m)
                if "sketch" in fields
                else None,
                "tension_unit": unpack_vec(fields["sketch_tension"], m)
                if "sketch_tension" in fields
                else None,
                "shape_id": fields["shape_id"],
                "depth": depth,
            }
            for row in rows:
                outcomes.append(
                    RowOutcome(row.source_line, "accepted", parent_id=parent_id)
                )
            del pending[parent_id]
            progress = True

    if pending:
        edges = {
            parent_id: {
                child
                for child in (
                    rows[0].candidate.cm1,
                    rows[0].candidate.bridge,
                    rows[0].candidate.cm2,
                )
                if child in pending_ids
            }
            for parent_id, rows in pending.items()
        }
        for parent_id, rows in pending.items():
            reason = _unresolved_reason(parent_id, edges)
            for row in rows:
                quarantine(row, reason, "unresolved after topological staging")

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
            {"_id": att["_id"]},
            {"$set": {k: v for k, v in att.items() if k != "_id"}},
            upsert=True,
        )
        for node in staged.values()
        for att in node["attestations"]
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
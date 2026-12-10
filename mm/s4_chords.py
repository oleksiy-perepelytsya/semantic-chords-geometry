"""S4: build L13 chord nodes, attestations, and per-chord attestation counts."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, TextIO

import numpy as np
from pymongo import UpdateOne
from pymongo.errors import PyMongoError

from mm.config import Config, load_config
from mm.db import BUILD_TIMEOUT_MS, connect, retry_mongo, scan_ids
from mm.ids import attestation_id, chord_id, cm_id
from mm.ingest import NormalizedRow, SourceScan, iter_scan, scan_sources
from mm.meta_chords import base_channels, base_relation_fields, tension_key
from mm.s2_terms import s2_is_running
from mm.s3_cm import s3_is_running
from mm.sketch import Sketch3
from mm.vectors import (
    VECTOR_SUBTYPE,
    l2_normalise,
    pack_vec,
    unpack_vec,
)
from mm.writer import graph_session

BUILD_ID = "build"
CHORD_BATCH_SIZE = 500
ATTESTATION_BATCH_SIZE = 1_000
DELETE_BATCH_SIZE = 5_000
CM_QUERY_CHUNK = 2_000


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class ChordSpec:
    cm1: str
    bridge: str
    cm2: str
    tension: dict[str, str | None]


@dataclass(frozen=True)
class AttestationSpec:
    att_id: str
    chord: str
    row: NormalizedRow


def collect_chords(
    scan: SourceScan,
) -> tuple[dict[str, ChordSpec], list[AttestationSpec], int]:
    """Collect unique chords, one attestation per valid row, and structures."""
    chords: dict[str, ChordSpec] = {}
    attestations: list[AttestationSpec] = []
    for record in iter_scan(scan):
        row = record.row
        if row is None:
            continue
        cm1 = cm_id(row.cm1_terms)
        bridge = cm_id(row.bridge_terms)
        cm2 = cm_id(row.cm2_terms)
        tension = {"cm1": row.tension["cm1"], "cm2": row.tension["cm2"]}
        cid = chord_id(cm1, bridge, cm2, tension)
        spec = ChordSpec(cm1, bridge, cm2, tension)
        existing = chords.get(cid)
        if existing is not None and existing != spec:
            raise RuntimeError(
                f"chord_id collision for {cid}: {existing!r} != {spec!r}"
            )
        chords[cid] = spec
        aid = attestation_id(
            file_sha=row.file_sha,
            source_line=row.source_line,
            cm1=cm1,
            bridge=bridge,
            cm2=cm2,
            tension=tension,
            tension_status=row.tension_status,
            source_mb_id=row.source_mb_id,
            source_level=row.source_level,
        )
        attestations.append(AttestationSpec(aid, cid, row))
    structures = len({(spec.cm1, spec.bridge, spec.cm2) for spec in chords.values()})
    return chords, attestations, structures


def theory_of_mind_by_chord(
    attestations: Iterable[AttestationSpec],
) -> dict[str, tuple[str, ...]]:
    """Aggregate distinct theory-of-mind entities per chord.

    A chord is the relation; each attestation is one proposal of it.  When a
    proposal came from a conversation with a person or another model rather
    than the author's own thinking, its ``theory_of_mind`` names that entity.
    The chord node carries the sorted union so searches can label it.
    """
    by_chord: dict[str, set[str]] = {}
    for spec in attestations:
        entity = spec.row.theory_of_mind
        if entity:
            by_chord.setdefault(spec.chord, set()).add(entity)
    return {
        chord: tuple(sorted(entities))
        for chord, entities in by_chord.items()
    }


def chord_document(
    cid: str,
    spec: ChordSpec,
    sketch: np.ndarray,
    theory_of_mind: Iterable[str] = (),
) -> dict[str, Any]:
    return {
        "_id": cid,
        "node_type": "chord",
        "level": 13,
        "cm1": spec.cm1,
        "bridge": spec.bridge,
        "cm2": spec.cm2,
        "tension": {"cm1": spec.tension["cm1"], "cm2": spec.tension["cm2"]},
        "theory_of_mind": sorted(set(theory_of_mind)),
        "sketch": pack_vec(sketch),
    }


def attestation_document(
    spec: AttestationSpec, file_sha: str
) -> dict[str, Any]:
    row = spec.row
    return {
        "_id": spec.att_id,
        "object_id": spec.chord,
        "object_type": "chord",
        "chord": spec.chord,
        "file_sha": file_sha,
        "source_line": row.source_line,
        "source_mb_id": row.source_mb_id,
        "source_level": row.source_level,
        "tension_status": row.tension_status,
        "author": row.author,
        "rationale": row.rationale,
        "grounding_probes": list(row.grounding_probes),
        "theory_of_mind": row.theory_of_mind,
        "independence": {"class": "unknown", "basis": "unknown"},
    }


def _chunks(items: list[Any], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _lock_path(config: Config):
    return config.embedding_cache_path.with_name("s4_chords.lock")


def s4_is_running(config: Config) -> bool:
    lock_path = _lock_path(config)
    if not lock_path.exists():
        return False
    with lock_path.open("r") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return False


def _acquire_lock(config: Config) -> TextIO:
    lock_path = _lock_path(config)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("w")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(
            f"another S4 run holds {lock_path}; wait for it or stop it first"
        ) from exc
    return handle


def _load_cm_vectors(
    nodes: Any, needed_cm_ids: list[str], dim: int
) -> tuple[dict[str, np.ndarray], list[str]]:
    vectors: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for chunk in _chunks(needed_cm_ids, CM_QUERY_CHUNK):
        found = {
            doc["_id"]: doc["vector"]
            for doc in nodes.find(
                {"_id": {"$in": chunk}, "node_type": "cm"},
                {"_id": 1, "vector": 1},
            )
        }
        for cid in chunk:
            blob = found.get(cid)
            if blob is None:
                missing.append(cid)
                continue
            if getattr(blob, "subtype", None) != VECTOR_SUBTYPE:
                raise RuntimeError(
                    f"CM {cid} vector is not BSON subtype {VECTOR_SUBTYPE}"
                )
            vector = unpack_vec(blob, dim)
            if not np.isfinite(vector).all():
                raise RuntimeError(f"CM {cid} vector is non-finite")
            norm = float(np.linalg.norm(vector))
            if abs(norm - 1.0) > 1e-4:
                raise RuntimeError(
                    f"CM {cid} vector is not unit norm (norm={norm:.6f})"
                )
            vectors[cid] = vector
    return vectors, missing


def run_s4(
    config: Config,
    *,
    dry_run: bool = False,
    force: bool = False,
    scan: SourceScan | None = None,
) -> dict[str, Any]:
    config.validate_database()
    if not dry_run and s2_is_running(config):
        raise RuntimeError("S2 is still running; finish it before running S4")
    if not dry_run and s3_is_running(config):
        raise RuntimeError("S3 is still running; finish it before running S4")

    started = time.perf_counter()
    model = str(config.embedding["model"])
    dim = int(config.embedding["d"])
    m = int(config.sketch["m"])
    seeds = [int(seed) for seed in config.sketch["seeds"]]
    scan = scan if scan is not None else scan_sources(config.source_paths)
    chords, attestations, structures = collect_chords(scan)
    if not chords:
        raise ValueError(f"source has no chords: {config.source_path}")

    needed_cm_ids = sorted(
        {spec.cm1 for spec in chords.values()}
        | {spec.bridge for spec in chords.values()}
        | {spec.cm2 for spec in chords.values()}
    )

    client = None
    lock: TextIO | None = None
    try:
        lock = None if dry_run else _acquire_lock(config)
        client = connect(config.mongo.uri, timeout_ms=BUILD_TIMEOUT_MS)
        db = client[config.mongo.database]
        meta = db[config.mongo.meta]
        nodes = db[config.mongo.nodes]
        attestations_coll = db[config.mongo.attestations]

        existing_meta = meta.find_one({"_id": BUILD_ID})
        if existing_meta is None:
            raise RuntimeError("bary_meta build document missing; run S0 first")

        cm_vectors, missing_cms = _load_cm_vectors(
            nodes, needed_cm_ids, dim
        )
        if missing_cms and not dry_run:
            preview = ", ".join(missing_cms[:5])
            raise RuntimeError(
                f"{len(missing_cms)} CM vectors missing from bary_memory "
                f"(e.g. {preview}); run S3 first"
            )

        geometry_id: str | None = None
        if config.is_v2:
            embedding_meta = existing_meta.get("embedding") or {}
            mu_sha = embedding_meta.get("mu_sha")
            if mu_sha is None:
                raise RuntimeError(
                    "S4 with an mm-v2 config requires embedding.mu_sha; run S2 first"
                )
            geometry_id = config.geometry_id(
                model_fingerprint=embedding_meta.get("fingerprint")
                or config.model_fingerprint,
                mu_sha=mu_sha,
            )

        stage = existing_meta.get("stages", {}).get("s4", {})
        counts = existing_meta.get("counts", {})
        chord_docs = nodes.count_documents({"node_type": "chord"})
        attestation_docs = attestations_coll.count_documents({})
        n_attest_total = sum(
            int(doc.get("n_attest", 0))
            for doc in nodes.find(
                {"node_type": "chord"}, {"n_attest": 1}
            )
        )
        chords_with_attestations = nodes.count_documents(
            {"node_type": "chord", "n_attest": {"$gte": 1}}
        )
        already_current = (
            not force
            and stage.get("status") == "done"
            and stage.get("file_sha") == scan.snapshot_sha
            and stage.get("model") == model
            and stage.get("d") == dim
            and stage.get("chords") == len(chords)
            and stage.get("attestations") == len(attestations)
            and counts.get("chords") == chord_docs
            and counts.get("attestations") == attestation_docs
            and chord_docs >= len(chords)
            and attestation_docs >= len(attestations)
            and n_attest_total >= len(attestations)
            and chords_with_attestations >= len(chords)
        )

        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "source_path": str(scan.source.path),
                "file_sha": scan.snapshot_sha,
                "model": model,
                "dim": dim,
                "chords": len(chords),
                "structures": structures,
                "attestations": len(attestations),
                "missing_cm_vectors": len(missing_cms),
                "would_write_chords": 0 if already_current else len(chords),
                "would_write_attestations": (
                    0 if already_current else len(attestations)
                ),
                "up_to_date": already_current,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            }

        if already_current:
            meta.update_one(
                {"_id": BUILD_ID},
                {"$set": {"status": "s4_done", "updated_at": _utcnow()}},
            )
            return {
                "ok": True,
                "dry_run": False,
                "up_to_date": True,
                "source_path": str(scan.source.path),
                "file_sha": scan.snapshot_sha,
                "model": model,
                "dim": dim,
                "chords": len(chords),
                "structures": structures,
                "attestations": len(attestations),
                "written": 0,
                "deleted_stale": 0,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            }

        now = _utcnow()
        meta.update_one(
            {"_id": BUILD_ID},
            {
                "$set": {
                    "status": "s4_in_progress",
                    "updated_at": now,
                    "stages.s4": {
                        "status": "in_progress",
                        "started_at": now,
                        "file_sha": scan.snapshot_sha,
                        "model": model,
                        "d": dim,
                        "chords": len(chords),
                        "structures": structures,
                        "attestations": len(attestations),
                    },
                }
            },
        )

        sketcher = Sketch3(dim, m, seeds)
        tom_by_chord = theory_of_mind_by_chord(attestations)
        written_chords = 0
        ops: list[UpdateOne] = []
        for cid, spec in chords.items():
            if geometry_id is not None:
                set_fields = base_channels(
                    config,
                    cm_vectors[spec.cm1],
                    cm_vectors[spec.bridge],
                    cm_vectors[spec.cm2],
                    spec.tension,
                )
                set_fields.update(base_relation_fields(geometry_id))
                # ``level`` is fixed at 13 for base chords and is written via
                # $setOnInsert; keeping it out of $set avoids a MongoDB conflict
                # from modifying the same path through both operators.
                set_fields.pop("level", None)
                set_fields["tension_key"] = tension_key(spec.tension)
            else:
                raw = sketcher(
                    cm_vectors[spec.cm1],
                    cm_vectors[spec.bridge],
                    cm_vectors[spec.cm2],
                )
                set_fields = {"sketch": pack_vec(l2_normalise(raw))}
            set_fields["theory_of_mind"] = sorted(
                set(tom_by_chord.get(cid, ()))
            )
            ops.append(
                UpdateOne(
                    {"_id": cid},
                    {
                        "$set": set_fields,
                        "$setOnInsert": {
                            "node_type": "chord",
                            "level": 13,
                            "cm1": spec.cm1,
                            "bridge": spec.bridge,
                            "cm2": spec.cm2,
                            "tension": {
                                "cm1": spec.tension["cm1"],
                                "cm2": spec.tension["cm2"],
                            },
                        },
                    },
                    upsert=True,
                )
            )
            if len(ops) >= CHORD_BATCH_SIZE:
                batch = ops
                retry_mongo(
                    lambda batch=batch: nodes.bulk_write(batch, ordered=False),
                    label="S4 chord write",
                )
                written_chords += len(batch)
                ops = []
        if ops:
            batch = ops
            retry_mongo(
                lambda batch=batch: nodes.bulk_write(batch, ordered=False),
                label="S4 chord write",
            )
            written_chords += len(batch)
            ops = []

        written_attestations = 0
        ops = []
        for spec in attestations:
            doc = attestation_document(spec, spec.row.file_sha)
            att_id = doc.pop("_id")
            ops.append(
                UpdateOne({"_id": att_id}, {"$set": doc}, upsert=True)
            )
            if len(ops) >= ATTESTATION_BATCH_SIZE:
                batch = ops
                retry_mongo(
                    lambda batch=batch: attestations_coll.bulk_write(
                        batch, ordered=False
                    ),
                    label="S4 attestation write",
                )
                written_attestations += len(batch)
                ops = []
        if ops:
            batch = ops
            retry_mongo(
                lambda batch=batch: attestations_coll.bulk_write(
                    batch, ordered=False
                ),
                label="S4 attestation write",
            )
            written_attestations += len(batch)
            ops = []

        # Retention: source omission is not deletion.  Attestations and chords
        # from earlier snapshots stay until an explicit graph-aware GC.

        counts_by_chord = {
            doc["_id"]: int(doc["n"])
            for doc in attestations_coll.aggregate(
                [{"$group": {"_id": "$chord", "n": {"$sum": 1}}}]
            )
        }
        missing_attestations = [
            cid for cid in chords if counts_by_chord.get(cid, 0) < 1
        ]
        if missing_attestations:
            preview = ", ".join(missing_attestations[:5])
            raise RuntimeError(
                f"{len(missing_attestations)} chords have no attestation "
                f"(e.g. {preview})"
            )

        updates = [
            UpdateOne(
                {"_id": cid}, {"$set": {"n_attest": counts_by_chord[cid]}}
            )
            for cid in chords
        ]
        for chunk in _chunks(updates, CHORD_BATCH_SIZE):
            batch = chunk
            retry_mongo(
                lambda batch=batch: nodes.bulk_write(batch, ordered=False),
                label="S4 n_attest update",
            )

        final_chord_count = nodes.count_documents({"node_type": "chord"})
        final_attestation_count = attestations_coll.count_documents({})
        if final_chord_count < len(chords):
            raise RuntimeError(
                f"retained chord count {final_chord_count} < source chords "
                f"{len(chords)}"
            )
        if final_attestation_count < len(attestations):
            raise RuntimeError(
                f"retained attestation count {final_attestation_count} < "
                f"source attestations {len(attestations)}"
            )
        if sum(counts_by_chord.values()) != final_attestation_count:
            raise RuntimeError("n_attest total does not match attestation count")

        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        finished = _utcnow()
        meta.update_one(
            {"_id": BUILD_ID},
            {
                "$set": {
                    "status": "s4_done",
                    "updated_at": finished,
                    "counts.chords": final_chord_count,
                    "counts.attestations": final_attestation_count,
                    "stages.s4": {
                        "status": "done",
                        "at": finished,
                        "file_sha": scan.snapshot_sha,
                        "model": model,
                        "d": dim,
                        "chords": final_chord_count,
                        "source_chords": len(chords),
                        "structures": structures,
                        "attestations": final_attestation_count,
                        "source_attestations": len(attestations),
                        "duration_ms": duration_ms,
                    },
                }
            },
        )

        return {
            "ok": True,
            "dry_run": False,
            "up_to_date": False,
            "source_path": str(scan.source.path),
            "file_sha": scan.snapshot_sha,
            "model": model,
            "dim": dim,
            "chords": len(chords),
            "retained_chords": final_chord_count,
            "source_chords": len(chords),
            "structures": structures,
            "attestations": len(attestations),
            "retained_attestations": final_attestation_count,
            "source_attestations": len(attestations),
            "written_chords": written_chords,
            "written_attestations": written_attestations,
            "duration_ms": duration_ms,
        }
    finally:
        if client is not None:
            client.close()
        if lock is not None:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ModelMemory S4: build L13 chords and attestations."
    )
    parser.add_argument("--config", default=None, help="Path to flat build config JSON.")
    parser.add_argument("--uri", default=None, help="Override MongoDB URI.")
    parser.add_argument("--database", default=None, help="Override database name.")
    parser.add_argument("--source", default=None, help="Override source JSONL path.")
    parser.add_argument(
        "--authored", default=None, help="Override the authored overlay JSONL path."
    )
    parser.add_argument("--dry-run", action="store_true", help="Report without writing.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild chords and attestations even if the source is current.",
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(
            args.config,
            uri=args.uri,
            database=args.database,
            source_path=args.source,
            authored_path=args.authored,
        )
        with graph_session(config, operation="s4", dry_run=args.dry_run):
            result = run_s4(config, dry_run=args.dry_run, force=args.force)
    except (ValueError, RuntimeError, FileNotFoundError, PyMongoError) as exc:
        print(f"S4 failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

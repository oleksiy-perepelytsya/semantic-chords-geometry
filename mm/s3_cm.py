"""S3: materialise L14 CM nodes from the source rows and S2 term vectors."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from datetime import datetime, timezone
from typing import Any, TextIO

import numpy as np
from pymongo import UpdateOne
from pymongo.errors import PyMongoError

from mm.config import Config, load_config
from mm.db import BUILD_TIMEOUT_MS, connect, retry_mongo, scan_ids
from mm.ids import cm_id, term_id
from mm.ingest import SourceScan, iter_scan, scan_sources
from mm.s2_terms import s2_is_running
from mm.vectors import VECTOR_SUBTYPE, l2_normalise, pack_vec, unpack_vec
from mm.writer import writer_session

BUILD_ID = "build"
WRITE_BATCH_SIZE = 500
DELETE_BATCH_SIZE = 5_000
TERM_QUERY_CHUNK = 2_000


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def collect_cms(scan: SourceScan) -> dict[str, tuple[str, ...]]:
    """Return ``cm_id -> sorted normalised terms`` for every valid row role."""
    cms: dict[str, tuple[str, ...]] = {}
    for record in iter_scan(scan):
        row = record.row
        if row is None:
            continue
        for role in (row.cm1_terms, row.bridge_terms, row.cm2_terms):
            key = tuple(sorted(role))
            cid = cm_id(key)
            existing = cms.get(cid)
            if existing is not None and existing != key:
                raise RuntimeError(
                    f"cm_id collision for {cid}: {existing!r} != {key!r}"
                )
            cms[cid] = key
    return cms


def _chunks(items: list[Any], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def centroid(vectors: list[np.ndarray]) -> np.ndarray:
    """Unweighted mean followed by L2 normalisation (order-independent)."""
    if not vectors:
        raise ValueError("cannot build a centroid without vectors")
    mean = np.mean(np.stack(vectors), axis=0, dtype=np.float32)
    return l2_normalise(mean)


def cm_document(cid: str, term_ids: list[str], vector: np.ndarray) -> dict[str, Any]:
    return {
        "_id": cid,
        "node_type": "cm",
        "level": 14,
        "ns": "authored",
        "terms": sorted(term_ids),
        "vector": pack_vec(vector),
    }


def _lock_path(config: Config):
    return config.embedding_cache_path.with_name("s3_cm.lock")


def s3_is_running(config: Config) -> bool:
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
            f"another S3 run holds {lock_path}; wait for it or stop it first"
        ) from exc
    return handle


def _load_term_vectors(
    nodes: Any, needed_term_ids: list[str], dim: int
) -> tuple[dict[str, np.ndarray], list[str]]:
    vectors: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for chunk in _chunks(needed_term_ids, TERM_QUERY_CHUNK):
        found = {
            doc["_id"]: doc["vector"]
            for doc in nodes.find(
                {"_id": {"$in": chunk}, "node_type": "term"},
                {"_id": 1, "vector": 1},
            )
        }
        for tid in chunk:
            blob = found.get(tid)
            if blob is None:
                missing.append(tid)
                continue
            if getattr(blob, "subtype", None) != VECTOR_SUBTYPE:
                raise RuntimeError(
                    f"term {tid} vector is not BSON subtype {VECTOR_SUBTYPE}"
                )
            vector = unpack_vec(blob, dim)
            if not np.isfinite(vector).all():
                raise RuntimeError(f"term {tid} vector is non-finite")
            norm = float(np.linalg.norm(vector))
            if abs(norm - 1.0) > 1e-4:
                raise RuntimeError(
                    f"term {tid} vector is not unit norm (norm={norm:.6f})"
                )
            vectors[tid] = vector
    return vectors, missing


def run_s3(
    config: Config,
    *,
    dry_run: bool = False,
    force: bool = False,
    scan: SourceScan | None = None,
) -> dict[str, Any]:
    config.validate_database()
    if not dry_run and s2_is_running(config):
        raise RuntimeError("S2 is still running; finish it before running S3")

    started = time.perf_counter()
    model = str(config.embedding["model"])
    dim = int(config.embedding["d"])
    scan = scan if scan is not None else scan_sources(config.source_paths)
    cms = collect_cms(scan)
    if not cms:
        raise ValueError(f"source has no CM term sets: {config.source_path}")

    needed_terms = {term for terms in cms.values() for term in terms}
    needed_term_ids = sorted(term_id(term) for term in needed_terms)

    client = None
    lock: TextIO | None = None
    try:
        lock = None if dry_run else _acquire_lock(config)
        client = connect(config.mongo.uri, timeout_ms=BUILD_TIMEOUT_MS)
        db = client[config.mongo.database]
        meta = db[config.mongo.meta]
        nodes = db[config.mongo.nodes]

        existing_meta = meta.find_one({"_id": BUILD_ID})
        if existing_meta is None:
            raise RuntimeError("bary_meta build document missing; run S0 first")

        vectors, missing_terms = _load_term_vectors(
            nodes, needed_term_ids, dim
        )
        if missing_terms and not dry_run:
            preview = ", ".join(missing_terms[:5])
            raise RuntimeError(
                f"{len(missing_terms)} term vectors missing from bary_memory "
                f"(e.g. {preview}); run S2 first"
            )

        stage = existing_meta.get("stages", {}).get("s3", {})
        counts = existing_meta.get("counts", {})
        cm_docs = nodes.count_documents({"node_type": "cm"})
        already_current = (
            not force
            and stage.get("status") == "done"
            and stage.get("file_sha") == scan.snapshot_sha
            and stage.get("model") == model
            and stage.get("d") == dim
            and stage.get("cms") == len(cms)
            and counts.get("cms") == cm_docs
            and cm_docs >= len(cms)
        )
        if dry_run:
            result: dict[str, Any] = {
                "ok": True,
                "dry_run": True,
                "source_path": str(scan.source.path),
                "file_sha": scan.snapshot_sha,
                "model": model,
                "dim": dim,
                "cms": len(cms),
                "terms_needed": len(needed_terms),
                "missing_term_vectors": len(missing_terms),
                "would_write": 0 if already_current else len(cms),
                "up_to_date": already_current,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            }
            return result

        if already_current:
            meta.update_one(
                {"_id": BUILD_ID},
                {"$set": {"status": "s3_done", "updated_at": _utcnow()}},
            )
            return {
                "ok": True,
                "dry_run": False,
                "up_to_date": True,
                "source_path": str(scan.source.path),
                "file_sha": scan.snapshot_sha,
                "model": model,
                "dim": dim,
                "cms": len(cms),
                "written": 0,
                "deleted_stale": 0,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            }

        now = _utcnow()
        meta.update_one(
            {"_id": BUILD_ID},
            {
                "$set": {
                    "status": "s3_in_progress",
                    "updated_at": now,
                    "stages.s3": {
                        "status": "in_progress",
                        "started_at": now,
                        "file_sha": scan.snapshot_sha,
                        "model": model,
                        "d": dim,
                        "cms": len(cms),
                        "terms": len(needed_terms),
                    },
                }
            },
        )

        geometry_id = None
        if config.is_v2:
            embedding_meta = existing_meta.get("embedding") or {}
            mu_sha = embedding_meta.get("mu_sha")
            if mu_sha is None:
                raise RuntimeError(
                    "S3 with an mm-v2 config requires embedding.mu_sha; run S2 first"
                )
            geometry_id = config.geometry_id(
                model_fingerprint=embedding_meta.get("fingerprint")
                or config.model_fingerprint,
                mu_sha=mu_sha,
            )

        written = 0
        ops: list[UpdateOne] = []
        for cid, norm_terms in cms.items():
            ids = [term_id(term) for term in norm_terms]
            stack = np.stack([vectors[tid] for tid in ids])
            cm_vector = centroid(list(stack))
            set_fields: dict[str, Any] = {
                "terms": sorted(ids),
                "vector": pack_vec(cm_vector),
            }
            if geometry_id is not None:
                set_fields["geometry_id"] = geometry_id
                set_fields["vector_status"] = "ready"
            ops.append(
                UpdateOne(
                    {"_id": cid},
                    {
                        "$set": set_fields,
                        "$setOnInsert": {
                            "node_type": "cm",
                            "level": 14,
                            "ns": "authored",
                        },
                    },
                    upsert=True,
                )
            )
            if len(ops) >= WRITE_BATCH_SIZE:
                batch = ops
                retry_mongo(
                    lambda batch=batch: nodes.bulk_write(batch, ordered=False),
                    label="S3 CM write",
                )
                written += len(batch)
                ops = []
        if ops:
            batch = ops
            retry_mongo(
                lambda batch=batch: nodes.bulk_write(batch, ordered=False),
                label="S3 CM write",
            )
            written += len(batch)
            ops = []

        final_count = nodes.count_documents({"node_type": "cm"})
        if final_count < len(cms):
            raise RuntimeError(
                f"retained CM count {final_count} < source cms {len(cms)}"
            )

        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        finished = _utcnow()
        meta.update_one(
            {"_id": BUILD_ID},
            {
                "$set": {
                    "status": "s3_done",
                    "updated_at": finished,
                    "counts.cms": final_count,
                    "stages.s3": {
                        "status": "done",
                        "at": finished,
                        "file_sha": scan.snapshot_sha,
                        "model": model,
                        "d": dim,
                        "cms": final_count,
                        "source_cms": len(cms),
                        "terms": len(needed_terms),
                        "duration_ms": duration_ms,
                    },
                    "stages.s4": {
                        "status": "stale",
                        "reason": "s3_rebuilt",
                        "at": finished,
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
            "cms": len(cms),
            "retained_cms": final_count,
            "source_cms": len(cms),
            "terms_needed": len(needed_terms),
            "written": written,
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
        description="ModelMemory S3: build L14 CM nodes from S2 term vectors."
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
        help="Rebuild CM nodes even if the source is current.",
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
        with writer_session(config, operation="s3", dry_run=args.dry_run):
            result = run_s3(config, dry_run=args.dry_run, force=args.force)
    except (ValueError, RuntimeError, FileNotFoundError, PyMongoError) as exc:
        print(f"S3 failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

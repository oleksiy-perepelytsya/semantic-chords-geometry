"""S2: embed the unique terms and materialise L15 term nodes."""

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
from mm.embed import (
    Embedder,
    EmbeddingCache,
    OllamaEmbedder,
    resolve_model_fingerprint,
)
from mm.ids import term_id
from mm.ingest import SourceScan, iter_scan, scan_sources
from mm.vectors import l2_normalise, pack_vec, unpack_vec, vector_sha
from mm.writer import graph_session

BUILD_ID = "build"
PROGRESS_EVERY_BATCHES = 5
WRITE_BATCH_SIZE = 500
DELETE_BATCH_SIZE = 5_000


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def collect_terms(scan: SourceScan) -> list[str]:
    terms: set[str] = set()
    for record in iter_scan(scan):
        row = record.row
        if row is None:
            continue
        terms.update(row.cm1_terms)
        terms.update(row.bridge_terms)
        terms.update(row.cm2_terms)
    return sorted(terms)


def _chunks(items: list[str], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _term_document(norm: str, vector: np.ndarray) -> dict[str, Any]:
    return {
        "_id": term_id(norm),
        "node_type": "term",
        "level": 15,
        "text": norm,
        "norm": norm,
        "vector": pack_vec(vector),
    }


def _cache_for(
    config: Config,
    *,
    read_only: bool,
    fingerprint: str | None = None,
    adopt: bool = False,
    provenance: str | None = None,
) -> EmbeddingCache:
    return EmbeddingCache(
        config.embedding_cache_path,
        model=str(config.embedding["model"]),
        dim=int(config.embedding["d"]),
        read_only=read_only,
        model_fingerprint=fingerprint,
        adopt_existing=adopt,
        adoption_provenance=provenance,
    )


def _model_fingerprint(config: Config) -> str | None:
    if config.model_fingerprint:
        return config.model_fingerprint
    return resolve_model_fingerprint(
        str(config.embedding_io["url"]), str(config.embedding["model"])
    )


def s2_is_running(config: Config) -> bool:
    lock_path = config.embedding_cache_path.with_name(
        config.embedding_cache_path.name + ".lock"
    )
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
    lock_path = config.embedding_cache_path.with_name(
        config.embedding_cache_path.name + ".lock"
    )
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("w")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(
            f"another S2 run holds {lock_path}; wait for it or stop it first"
        ) from exc
    return handle


def _embedder_for(config: Config) -> OllamaEmbedder:
    io = config.embedding_io
    return OllamaEmbedder(
        url=str(io["url"]),
        model=str(config.embedding["model"]),
        dim=int(config.embedding["d"]),
        batch_size=int(io["batch_size"]),
        num_thread=int(io["num_thread"]),
        num_gpu=int(io["num_gpu"]),
        timeout_seconds=float(io["timeout_seconds"]),
        retries=int(io["retries"]),
        keep_alive=str(io["keep_alive"]),
    )


def _load_vectors(
    terms: list[str],
    cache: EmbeddingCache,
    embedder: Embedder,
    *,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], int, int]:
    vectors = cache.get_many(terms)
    missing = [term for term in terms if term not in vectors]
    cached_count = len(vectors)
    if not missing:
        return vectors, cached_count, 0

    print(
        f"S2 embeddings: {len(terms):,} terms, {cached_count:,} cached, "
        f"{len(missing):,} to embed; model={embedder.model} dim={embedder.dim} "
        f"batch={batch_size} threads={getattr(embedder, 'num_thread', '?')}",
        flush=True,
    )

    embedded = 0
    started = time.perf_counter()
    for batch_no, batch in enumerate(_chunks(missing, batch_size), start=1):
        raw_fresh = embedder.embed(batch)
        if len(raw_fresh) != len(batch):
            raise RuntimeError(
                f"embedder returned {len(raw_fresh)} vectors for {len(batch)} terms"
            )
        fresh = [l2_normalise(vector) for vector in raw_fresh]
        vectors.update(zip(batch, fresh, strict=True))
        cache.put_many(dict(zip(batch, fresh, strict=True)))
        embedded += len(batch)
        if batch_no % PROGRESS_EVERY_BATCHES == 0 or embedded == len(missing):
            elapsed = time.perf_counter() - started
            rate = embedded / elapsed if elapsed > 0 else 0.0
            remaining = len(missing) - embedded
            eta_seconds = remaining / rate if rate > 0 else float("inf")
            print(
                f"S2 embeddings: {embedded:,}/{len(missing):,} "
                f"({rate:.2f} terms/s, ETA {eta_seconds / 3600:.1f}h)",
                flush=True,
            )
    return vectors, cached_count, embedded


def run_s2(
    config: Config,
    *,
    dry_run: bool = False,
    force: bool = False,
    recenter: bool = False,
    adopt_cache: bool = False,
    embedder: Embedder | None = None,
    scan: SourceScan | None = None,
) -> dict[str, Any]:
    config.validate_database()
    started = time.perf_counter()
    model = str(config.embedding["model"])
    dim = int(config.embedding["d"])
    fingerprint = _model_fingerprint(config)
    if fingerprint is None and config.is_v2:
        raise RuntimeError(
            "could not resolve the embedding model fingerprint; an alias alone "
            "is not sufficient for an mm-v2 build"
        )
    scan = scan if scan is not None else scan_sources(config.source_paths)
    terms = collect_terms(scan)
    if not terms:
        raise ValueError(f"source has no terms: {config.source_path}")

    if dry_run:
        cache = _cache_for(config, read_only=True, fingerprint=fingerprint)
        try:
            cached = cache.get_many(terms)
            return {
                "ok": True,
                "dry_run": True,
                "source_path": str(scan.source.path),
                "file_sha": scan.snapshot_sha,
                "model": model,
                "fingerprint": fingerprint,
                "dim": dim,
                "terms": len(terms),
                "cache_path": str(config.embedding_cache_path),
                "cache_exists": config.embedding_cache_path.exists(),
                "cached": len(cached),
                "missing": len(terms) - len(cached),
                "would_embed": len(terms) - len(cached),
                "cache_rows": cache.count(),
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        finally:
            cache.close()

    client = None
    cache: EmbeddingCache | None = None
    lock: TextIO | None = None
    try:
        lock = _acquire_lock(config)
        client = connect(config.mongo.uri, timeout_ms=BUILD_TIMEOUT_MS)
        db = client[config.mongo.database]
        meta = db[config.mongo.meta]
        nodes = db[config.mongo.nodes]
        existing_meta = meta.find_one({"_id": BUILD_ID})
        if existing_meta is None:
            raise RuntimeError("bary_meta build document missing; run S0 first")

        embedding_meta = existing_meta.get("embedding") or {}
        recorded_fingerprint = embedding_meta.get("fingerprint")
        # Bind legacy rows (no recorded digest) or the same generation
        # automatically; only a genuinely different digest needs the explicit
        # --adopt-cache flag (otherwise the model changed and we re-embed).
        adopt = (
            adopt_cache
            or recorded_fingerprint is None
            or recorded_fingerprint == fingerprint
        )
        provenance = None
        if adopt:
            reason = (
                "operator:adopt-cache"
                if adopt_cache
                else (
                    "legacy-cache-bind"
                    if recorded_fingerprint is None
                    else "same-generation"
                )
            )
            provenance = f"{reason}@{fingerprint}"

        cache = _cache_for(
            config,
            read_only=False,
            fingerprint=fingerprint,
            adopt=adopt,
            provenance=provenance,
        )
        if embedder is None:
            embedder = _embedder_for(config)

        # Retention: source omission is not deletion.  The active mu is frozen
        # for incremental additions; only an explicit recenter (or a first
        # build) recomputes it, and then over every retained term.
        retained_terms = {
            doc["norm"]
            for doc in nodes.find({"node_type": "term"}, {"norm": 1})
            if doc.get("norm")
        }
        embedding_meta = existing_meta.get("embedding") or {}
        active_mu = None
        if embedding_meta.get("mu") is not None:
            active_mu = unpack_vec(embedding_meta["mu"], dim)
        do_recenter = recenter or active_mu is None
        target_terms = sorted(
            set(terms) | (retained_terms if do_recenter else set())
        )
        if recenter:
            # A partial snapshot must not recenter: retained objects outside the
            # source would stay on the old centring. Full regeneration is a
            # separate, dependency-ordered operation.
            retained_only = retained_terms - set(terms)
            if retained_only:
                raise RuntimeError(
                    f"recenter requires a full snapshot; {len(retained_only)} "
                    "retained terms are absent from the source. Run a full "
                    "regeneration instead."
                )

        vectors = cache.get_many(terms)
        missing = [term for term in terms if term not in vectors]
        stage = existing_meta.get("stages", {}).get("s2", {})
        counts = existing_meta.get("counts", {})
        term_docs = nodes.count_documents({"node_type": "term"})
        already_current = (
            not force
            and not do_recenter
            and not missing
            and stage.get("status") == "done"
            and stage.get("file_sha") == scan.snapshot_sha
            and stage.get("model") == model
            and stage.get("fingerprint") == fingerprint
            and stage.get("d") == dim
            and stage.get("terms") == len(terms)
            and term_docs >= len(terms)
            and counts.get("terms") == term_docs
        )
        if already_current:
            meta.update_one(
                {"_id": BUILD_ID},
                {
                    "$set": {
                        "status": "s2_done",
                        "updated_at": _utcnow(),
                    }
                },
            )
            return {
                "ok": True,
                "dry_run": False,
                "up_to_date": True,
                "source_path": str(scan.source.path),
                "file_sha": scan.snapshot_sha,
                "model": model,
                "dim": dim,
                "terms": len(terms),
                "embedded": 0,
                "cached": len(vectors),
                "cache_path": str(config.embedding_cache_path),
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            }

        now = _utcnow()
        meta.update_one(
            {"_id": BUILD_ID},
            {
                "$set": {
                    "status": "s2_in_progress",
                    "updated_at": now,
                    "stages.s2": {
                        "status": "in_progress",
                        "started_at": now,
                        "file_sha": scan.snapshot_sha,
                        "model": model,
                        "d": dim,
                        "terms": len(terms),
                        "batch_size": int(config.embedding_io["batch_size"]),
                        "num_thread": int(config.embedding_io["num_thread"]),
                        "num_gpu": int(config.embedding_io["num_gpu"]),
                        "timeout_seconds": float(
                            config.embedding_io["timeout_seconds"]
                        ),
                        "retries": int(config.embedding_io["retries"]),
                    },
                }
            },
        )

        vectors, cached_count, embedded_count = _load_vectors(
            target_terms,
            cache,
            embedder,
            batch_size=int(config.embedding_io["batch_size"]),
        )

        if do_recenter:
            mu = np.zeros(dim, dtype=np.float64)
            for term in target_terms:
                mu += vectors[term]
            mu = (mu / len(target_terms)).astype(np.float32)
        else:
            assert active_mu is not None
            mu = active_mu
        mu_sha = vector_sha(mu)
        geometry_id = None
        if config.is_v2:
            geometry_id = config.geometry_id(
                model_fingerprint=fingerprint, mu_sha=mu_sha
            )

        written = 0
        ops: list[UpdateOne] = []
        for term in target_terms:
            centred = l2_normalise(vectors[term] - mu)
            set_fields: dict[str, Any] = {
                "vector": pack_vec(centred),
                "norm": term,
            }
            if geometry_id is not None:
                set_fields["geometry_id"] = geometry_id
                set_fields["vector_status"] = "ready"
            ops.append(
                UpdateOne(
                    {"_id": term_id(term)},
                    {
                        "$set": set_fields,
                        "$setOnInsert": {
                            "node_type": "term",
                            "level": 15,
                            "text": term,
                        },
                    },
                    upsert=True,
                )
            )
            if len(ops) >= WRITE_BATCH_SIZE:
                batch = ops
                retry_mongo(
                    lambda batch=batch: nodes.bulk_write(batch, ordered=False),
                    label="S2 term write",
                )
                written += len(batch)
                ops = []
        if ops:
            batch = ops
            retry_mongo(
                lambda batch=batch: nodes.bulk_write(batch, ordered=False),
                label="S2 term write",
            )
            written += len(batch)
            ops = []

        final_count = nodes.count_documents({"node_type": "term"})
        if final_count < len(terms):
            raise RuntimeError(
                f"retained term count {final_count} < source terms {len(terms)}"
            )

        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        finished = _utcnow()
        stage_doc = {
            "status": "done",
            "at": finished,
            "file_sha": scan.snapshot_sha,
            "model": model,
            "d": dim,
            "terms": final_count,
            "source_terms": len(terms),
            "recentered": do_recenter,
            "mu_sha": mu_sha,
            "fingerprint": fingerprint,
            "cache_adopted": cache.adopted,
            "cached": cached_count,
            "embedded": embedded_count,
            "cache_path": str(config.embedding_cache_path),
            "batch_size": int(config.embedding_io["batch_size"]),
            "num_thread": int(config.embedding_io["num_thread"]),
            "num_gpu": int(config.embedding_io["num_gpu"]),
            "timeout_seconds": float(config.embedding_io["timeout_seconds"]),
            "retries": int(config.embedding_io["retries"]),
            "duration_ms": duration_ms,
        }
        meta.update_one(
            {"_id": BUILD_ID},
            {
                "$set": {
                    "status": "s2_done",
                    "updated_at": finished,
                    "counts.terms": final_count,
                    "embedding.mu": pack_vec(mu),
                    "embedding.mu_sha": mu_sha,
                    "embedding.fingerprint": fingerprint,
                    "embedding.dimensions": dim,
                    "embedding.cache_adopted": cache.adopted,
                    "embedding.cache_adoption_provenance": provenance,
                    "embedding.term_count": final_count,
                    "stages.s2": stage_doc,
                    "stages.s3": {
                        "status": "stale",
                        "reason": "s2_rebuilt",
                        "at": finished,
                    },
                    "stages.s4": {
                        "status": "stale",
                        "reason": "s2_rebuilt",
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
            "fingerprint": fingerprint,
            "dim": dim,
            "terms": len(terms),
            "retained_terms": final_count,
            "source_terms": len(terms),
            "recentered": do_recenter,
            "cached": cached_count,
            "cache_adopted": cache.adopted,
            "embedded": embedded_count,
            "written": written,
            "mu_sha": mu_sha,
            "cache_path": str(config.embedding_cache_path),
            "cache_rows": cache.count(),
            "duration_ms": duration_ms,
        }
    finally:
        # A failure leaves the stage as in_progress; cache commits make a
        # rerun cheap.
        if cache is not None:
            cache.close()
        if client is not None:
            client.close()
        if lock is not None:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ModelMemory S2: embed unique terms and write L15 term nodes."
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
        help="Rebuild term nodes even if the source and cache are current.",
    )
    parser.add_argument(
        "--recenter",
        action="store_true",
        help="Recompute mu over every retained term and re-center them.",
    )
    parser.add_argument(
        "--adopt-cache",
        action="store_true",
        help="Force adoption of alias-only cache rows even when the resolved "
        "digest differs from the recorded generation (records provenance).",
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
        with graph_session(config, operation="s2", dry_run=args.dry_run):
            result = run_s2(
                config,
                dry_run=args.dry_run,
                force=args.force,
                recenter=args.recenter,
                adopt_cache=args.adopt_cache,
            )
    except (ValueError, RuntimeError, FileNotFoundError, PyMongoError) as exc:
        print(f"S2 failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

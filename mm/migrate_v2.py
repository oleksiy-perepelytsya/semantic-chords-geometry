"""P2 migration: backfill geometry onto an existing flat graph.

Adds, without deleting anything:

* ``geometry_id`` and ``vector_status`` on terms and CMs;
* ``sketch_raw`` / ``sketch_norm`` / ``sketch``, the tension-aware channel,
  profile names, ``depth`` / ``level`` / ``shape_id`` / ``tension_key``, and
  per-channel statuses on base chords;
* ``mm-v2`` schema/geometry metadata on the build document.

The migration is idempotent and resumable: a rerun skips already-migrated
chords, and any degenerate channel is recorded as ``unavailable`` rather than
fabricated.  Rollback is a database snapshot; the migration is additive-only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Iterable

import numpy as np
from pymongo import UpdateOne
from pymongo.errors import PyMongoError

from mm.config import PROJECT_ROOT, Config, load_config
from mm.db import BUILD_TIMEOUT_MS, connect, retry_mongo
from mm.embed import resolve_model_fingerprint
from mm.meta_chords import (
    BASE_SKETCH_PROFILE,
    BASE_TENSION_SKETCH_PROFILE,
    META_SKETCH_PROFILE,
    META_TENSION_SKETCH_PROFILE,
    base_channels,
    base_relation_fields,
    tension_key,
)
from mm.sketch import Sketch3
from mm.vectors import VECTOR_SUBTYPE, raw_norm_unit, unpack_vec
from mm.writer import GraphStateStore, assert_schema, writer_session

BUILD_ID = "build"
DEFAULT_BATCH = 2_000
DEFAULT_V2_CONFIG = PROJECT_ROOT / "config" / "mm-v2.json"
CM_VECTOR_CHUNK = 4_000
UNIT_TOLERANCE = 1e-5
CM_CACHE_LIMIT = 250_000

CHORD_PROJECTION = {
    "_id": 1,
    "cm1": 1,
    "bridge": 1,
    "cm2": 1,
    "tension": 1,
    "sketch": 1,
    "sketch_profile": 1,
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _chunks(items: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _load_cm_vectors(nodes: Any, ids: list[str], dim: int) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    if not ids:
        return out
    for chunk in _chunks(list(ids), CM_VECTOR_CHUNK):
        for doc in nodes.find(
            {"_id": {"$in": chunk}, "node_type": "cm"}, {"vector": 1}
        ):
            blob = doc.get("vector")
            if blob is None or getattr(blob, "subtype", None) != VECTOR_SUBTYPE:
                continue
            vector = unpack_vec(blob, dim)
            if np.isfinite(vector).all():
                out[doc["_id"]] = vector
    return out


def resolve_geometry_context(config: Config, meta_doc: dict[str, Any]) -> dict[str, Any]:
    """Resolve the geometry generation id from the build document and model."""
    embedding = meta_doc.get("embedding") or {}
    mu_sha = embedding.get("mu_sha")
    fingerprint = embedding.get("fingerprint") or config.model_fingerprint
    if fingerprint is None:
        fingerprint = resolve_model_fingerprint(
            str(config.embedding_io["url"]), str(config.embedding["model"])
        )
    if mu_sha is None:
        raise RuntimeError(
            "bary_meta.embedding.mu_sha is missing; run S2 before migrating"
        )
    geometry_id = config.geometry_id(
        model_fingerprint=fingerprint, mu_sha=mu_sha
    )
    return {
        "mu_sha": mu_sha,
        "model_fingerprint": fingerprint,
        "geometry_id": geometry_id,
    }


def _sample_drift(
    config: Config, nodes: Any, *, limit: int
) -> dict[str, Any]:
    dim = int(config.embedding["d"])
    m = int(config.sketch["m"])
    sketcher = Sketch3(dim, m, [int(s) for s in config.sketch["seeds"]])
    sampled = 0
    skipped = 0
    max_error = 0.0
    for doc in nodes.find(
        {"node_type": "chord"},
        {"cm1": 1, "bridge": 1, "cm2": 1, "sketch": 1},
    ).limit(limit):
        cm_ids = [doc.get("cm1"), doc.get("bridge"), doc.get("cm2")]
        vectors = _load_cm_vectors(nodes, [c for c in cm_ids if c], dim)
        if any(c not in vectors for c in cm_ids) or doc.get("sketch") is None:
            skipped += 1
            continue
        raw = sketcher(vectors[cm_ids[0]], vectors[cm_ids[1]], vectors[cm_ids[2]])
        _raw, _norm, unit, _reason = raw_norm_unit(raw)
        if unit is None:
            skipped += 1
            continue
        error = 1.0 - float(np.dot(unit, unpack_vec(doc["sketch"], m)))
        max_error = max(max_error, error)
        sampled += 1
    return {
        "sampled": sampled,
        "skipped": skipped,
        "max_cosine_error": max_error,
        "within_tolerance": max_error <= UNIT_TOLERANCE,
    }


def preflight(config: Config, *, sample: int = 200) -> dict[str, Any]:
    config.validate_database()
    if not config.is_v2:
        raise RuntimeError(
            "migrate_v2 requires an mm-v2 configuration (config/mm-v2.json)"
        )
    client = connect(config.mongo.uri, timeout_ms=BUILD_TIMEOUT_MS)
    try:
        db = client[config.mongo.database]
        nodes = db[config.mongo.nodes]
        meta_doc = db[config.mongo.meta].find_one({"_id": BUILD_ID})
        if meta_doc is None:
            raise RuntimeError("bary_meta build document missing; run S0 first")
        ctx = resolve_geometry_context(config, meta_doc)
        counts = {
            "term": nodes.count_documents({"node_type": "term"}),
            "cm": nodes.count_documents({"node_type": "cm"}),
            "chord": nodes.count_documents({"node_type": "chord"}),
            "attestations": db[config.mongo.attestations].count_documents({}),
        }
        needs = {
            "term": nodes.count_documents(
                {"node_type": "term", "geometry_id": {"$ne": ctx["geometry_id"]}}
            ),
            "cm": nodes.count_documents(
                {"node_type": "cm", "geometry_id": {"$ne": ctx["geometry_id"]}}
            ),
            "chord": nodes.count_documents(
                {
                    "node_type": "chord",
                    "sketch_profile": {"$ne": BASE_SKETCH_PROFILE},
                }
            ),
        }
        return {
            "ok": True,
            "database": config.mongo.database,
            "schema_version": meta_doc.get("schema_version"),
            "counts": counts,
            "needs_migration": needs,
            "geometry_id": ctx["geometry_id"],
            "mu_sha": ctx["mu_sha"],
            "model_fingerprint": ctx["model_fingerprint"],
            "profile_fingerprints": config.profile_fingerprints(),
            "sample_drift": _sample_drift(config, nodes, limit=sample),
        }
    finally:
        client.close()


def _set_geometry_fields(
    nodes: Any, node_type: str, geometry_id: str, *, apply: bool
) -> dict[str, Any]:
    query = {"node_type": node_type, "geometry_id": {"$ne": geometry_id}}
    if not apply:
        return {"type": node_type, "would_update": nodes.count_documents(query)}
    result = retry_mongo(
        lambda: nodes.update_many(
            query, {"$set": {"geometry_id": geometry_id, "vector_status": "ready"}}
        ),
        label=f"migrate {node_type} geometry",
    )
    return {
        "type": node_type,
        "matched": int(result.matched_count),
        "updated": int(result.modified_count),
    }


def _backfill_chords(
    config: Config,
    nodes: Any,
    geometry_id: str,
    *,
    apply: bool,
    batch_size: int,
    limit: int | None,
    rebuild: bool,
    allow_drift: bool,
) -> dict[str, Any]:
    dim = int(config.embedding["d"])
    m = int(config.sketch["m"])
    base_filter: dict[str, Any] = {"node_type": "chord"}
    if not rebuild:
        # Resume selection must include chords whose geometry is stale, not just
        # those missing the profile, so a previous generation is fully rebuilt.
        base_filter["$or"] = [
            {"sketch_profile": {"$ne": BASE_SKETCH_PROFILE}},
            {"geometry_id": {"$ne": geometry_id}},
        ]

    processed = 0
    written = 0
    statuses: Counter[str] = Counter()
    max_error = 0.0
    cm_cache: dict[str, np.ndarray] = {}
    last_id: Any = None

    while True:
        if limit is not None and processed >= limit:
            break
        page_limit = batch_size
        if limit is not None:
            page_limit = min(page_limit, limit - processed)
        query = dict(base_filter)
        if last_id is not None:
            query["_id"] = {"$gt": last_id}
        page = list(
            nodes.find(query, CHORD_PROJECTION).sort("_id", 1).limit(page_limit)
        )
        if not page:
            break
        last_id = page[-1]["_id"]

        ops: list[UpdateOne] = []
        for doc in page:
            processed += 1
            cm_ids = [doc.get("cm1"), doc.get("bridge"), doc.get("cm2")]
            needed = [c for c in cm_ids if c and c not in cm_cache]
            if needed:
                cm_cache.update(_load_cm_vectors(nodes, needed, dim))
            vectors = [cm_cache.get(c) for c in cm_ids]
            if any(vector is None for vector in vectors):
                statuses["missing_cm_vector"] += 1
                if apply:
                    ops.append(
                        UpdateOne(
                            {"_id": doc["_id"]},
                            {
                                "$set": {
                                    "geometry_id": geometry_id,
                                    "vector_status": "unavailable",
                                    "tension_vector_status": "unavailable",
                                    "vector_status_reason": "missing_cm_vector",
                                    "depth": 0,
                                    "level": 13,
                                    "tension_key": tension_key(
                                        doc.get("tension")
                                    ),
                                }
                            },
                        )
                    )
                continue

            tension = doc.get("tension") or {"cm1": None, "cm2": None}
            fields = base_channels(
                config, vectors[0], vectors[1], vectors[2], tension
            )
            old = doc.get("sketch")
            if old is not None and fields.get("sketch") is not None:
                error = 1.0 - float(
                    np.dot(
                        unpack_vec(fields["sketch"], m), unpack_vec(old, m)
                    )
                )
                max_error = max(max_error, error)
                if error > UNIT_TOLERANCE and not allow_drift:
                    raise RuntimeError(
                        f"chord {doc['_id']} unit-vector drift {error:.3e} "
                        f"exceeds {UNIT_TOLERANCE:.1e}; inspect before applying "
                        f"(or pass --allow-drift)"
                    )
            fields.update(base_relation_fields(geometry_id))
            fields["tension_key"] = tension_key(tension)
            statuses[str(fields.get("vector_status", "ready"))] += 1
            if apply:
                ops.append(UpdateOne({"_id": doc["_id"]}, {"$set": fields}))

        if apply and ops:
            batch = ops
            retry_mongo(
                lambda: nodes.bulk_write(batch, ordered=False),
                label="migrate chord backfill",
            )
            written += len(batch)
        if len(cm_cache) > CM_CACHE_LIMIT:
            cm_cache.clear()

    return {
        "processed": processed,
        "written": written,
        "max_cosine_error": max_error,
        "within_tolerance": max_error <= UNIT_TOLERANCE,
        "statuses": dict(sorted(statuses.items())),
    }


def _write_meta(
    config: Config,
    meta: Any,
    ctx: dict[str, Any],
    stats: dict[str, Any],
) -> None:
    now = _utcnow()
    meta.update_one(
        {"_id": BUILD_ID},
        {
            "$set": {
                "schema_version": config.schema_version,
                "id_scheme": config.id_scheme,
                "config_sha": config.config_sha,
                "structural_meta_version": config.structural_meta_version,
                "embedding_dimensions": config.embedding_dimensions,
                "incremental_centering": config.incremental_centering,
                "cm_weighting": config.cm_weighting,
                "base_sketch": config.base_sketch,
                "meta_sketch": config.meta_sketch,
                "base_tension_sketch": config.base_tension_sketch,
                "meta_tension_sketch": config.meta_tension_sketch,
                "tension_basis": config.tension_basis,
                "norm_floor": config.norm_floor,
                "meta_max_depth": config.meta_max_depth,
                "tension_similarity": config.tension_similarity,
                "score_version": config.score_version,
                "role_weights": list(config.role_weights),
                "search_config_sha": config.search_config_sha(),
                "geometry_id": ctx["geometry_id"],
                "profile_fingerprints": config.profile_fingerprints(),
                "embedding.fingerprint": ctx["model_fingerprint"],
                "schema_migrated_at": now,
                "migrations.v2": {
                    "at": now,
                    "geometry_id": ctx["geometry_id"],
                    "mu_sha": ctx["mu_sha"],
                    "model_fingerprint": ctx["model_fingerprint"],
                    "stats": stats,
                },
            }
        },
    )


def _assert_complete(config: Config, nodes: Any, geometry_id: str) -> None:
    """Fail if the generation is not fully migrated before activation."""
    issues: list[str] = []
    for node_type in ("term", "cm"):
        total = nodes.count_documents({"node_type": node_type})
        done = nodes.count_documents(
            {"node_type": node_type, "geometry_id": geometry_id}
        )
        if done != total:
            issues.append(f"{node_type} {done}/{total}")
    profiles = {
        "chord": (BASE_SKETCH_PROFILE, BASE_TENSION_SKETCH_PROFILE),
        "meta_chord": (META_SKETCH_PROFILE, META_TENSION_SKETCH_PROFILE),
    }
    for node_type, (base_profile, tension_profile) in profiles.items():
        total = nodes.count_documents({"node_type": node_type})
        baseline = nodes.count_documents(
            {
                "node_type": node_type,
                "geometry_id": geometry_id,
                "sketch_profile": base_profile,
            }
        )
        tension = nodes.count_documents(
            {
                "node_type": node_type,
                "geometry_id": geometry_id,
                "tension_sketch_profile": tension_profile,
            }
        )
        if baseline != total or tension != total:
            issues.append(
                f"{node_type} profiles {baseline}/{tension} of {total}"
            )
    if issues:
        raise RuntimeError(
            "migration incomplete; refusing to activate: " + "; ".join(issues)
        )


def run_migration(
    config: Config,
    *,
    apply: bool = False,
    batch_size: int = DEFAULT_BATCH,
    limit: int | None = None,
    rebuild: bool = False,
    allow_drift: bool = False,
) -> dict[str, Any]:
    config.validate_database()
    if not config.is_v2:
        raise RuntimeError(
            "migrate_v2 requires an mm-v2 configuration (config/mm-v2.json)"
        )
    started = time.perf_counter()
    client = connect(config.mongo.uri, timeout_ms=BUILD_TIMEOUT_MS)
    try:
        db = client[config.mongo.database]
        nodes = db[config.mongo.nodes]
        meta = db[config.mongo.meta]
        meta_doc = meta.find_one({"_id": BUILD_ID})
        if meta_doc is None:
            raise RuntimeError("bary_meta build document missing; run S0 first")
        assert_schema(config, meta, allow_migration=True)
        ctx = resolve_geometry_context(config, meta_doc)

        full = limit is None
        store = GraphStateStore(config, meta)
        with writer_session(
            config,
            operation="migrate-v2",
            state_store=store,
            dry_run=not apply,
            finalize=full,
        ):
            terms = _set_geometry_fields(
                nodes, "term", ctx["geometry_id"], apply=apply
            )
            cms = _set_geometry_fields(
                nodes, "cm", ctx["geometry_id"], apply=apply
            )
            chords = _backfill_chords(
                config,
                nodes,
                ctx["geometry_id"],
                apply=apply,
                batch_size=batch_size,
                limit=limit,
                rebuild=rebuild,
                allow_drift=allow_drift,
            )
            if apply and full:
                # Only a complete, generation-consistent pass may flip the
                # global schema and mark the graph ready.
                _assert_complete(config, nodes, ctx["geometry_id"])
                _write_meta(config, meta, ctx, {
                    "terms": terms,
                    "cms": cms,
                    "chords": chords,
                })

        return {
            "ok": True,
            "apply": apply,
            "complete": full,
            "database": config.mongo.database,
            "geometry_id": ctx["geometry_id"],
            "model_fingerprint": ctx["model_fingerprint"],
            "terms": terms,
            "cms": cms,
            "chords": chords,
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        }
    finally:
        client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "ModelMemory P2 migration: backfill baseline + tension geometry. "
            "Without --apply this only reports."
        )
    )
    parser.add_argument("--config", default=None, help="Path to build config JSON.")
    parser.add_argument("--uri", default=None, help="Override MongoDB URI.")
    parser.add_argument("--database", default=None, help="Override database name.")
    parser.add_argument("--source", default=None, help="Override source JSONL path.")
    parser.add_argument(
        "--authored", default=None, help="Override the authored overlay JSONL path."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the migration. Without it, report only.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH, help="Chord page size."
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Cap the number of chords processed."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Recompute chords even if already migrated.",
    )
    parser.add_argument(
        "--allow-drift",
        action="store_true",
        help="Accept unit-vector drift above the tolerance instead of aborting.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Print the read-only preflight report and exit.",
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(
            args.config if args.config is not None else DEFAULT_V2_CONFIG,
            uri=args.uri,
            database=args.database,
            source_path=args.source,
            authored_path=args.authored,
        )
        if args.preflight or not args.apply:
            result = preflight(config)
        else:
            result = run_migration(
                config,
                apply=True,
                batch_size=args.batch_size,
                limit=args.limit,
                rebuild=args.rebuild,
                allow_drift=args.allow_drift,
            )
    except (ValueError, RuntimeError, FileNotFoundError, PyMongoError) as exc:
        print(f"migrate_v2 failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
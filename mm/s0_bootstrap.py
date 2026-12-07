"""S0: validate configuration, create collections, write build metadata."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from typing import Any

from pymongo.errors import PyMongoError

from mm.config import Config, load_config
from mm.db import BUILD_TIMEOUT_MS, connect, ensure_collections
from mm.writer import writer_session

BUILD_ID = "build"
ZERO_COUNTS = {
    "source_rows": 0,
    "valid_rows": 0,
    "quarantined_rows": 0,
    "terms": 0,
    "cms": 0,
    "chords": 0,
    "meta_chords": 0,
    "attestations": 0,
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def build_document(config: Config, now: datetime) -> dict[str, Any]:
    doc = {
        "_id": BUILD_ID,
        "schema_version": config.schema_version,
        "id_scheme": config.id_scheme,
        "config_sha": config.config_sha,
        "status": "s0_done",
        "created_at": now,
        "updated_at": now,
        "source": {
            "path": str(config.source_path),
            "file_sha": None,
        },
        "store": {
            "database": config.mongo.database,
            "collections": {
                "nodes": config.mongo.nodes,
                "attestations": config.mongo.attestations,
                "meta": config.mongo.meta,
                "quarantine": config.mongo.quarantine,
            },
        },
        "normalization": config.normalization,
        "embedding": config.embedding,
        "sketch": config.sketch,
        "node_types": config.node_types,
        "vector_fields": config.vector_fields,
        "counts": dict(ZERO_COUNTS),
    }
    if config.is_v2:
        doc.update(
            {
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
                "profile_fingerprints": config.profile_fingerprints(),
            }
        )
    return doc


def write_build_meta(
    config: Config,
    *,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Create collections and upsert the build metadata document."""
    config.validate_database()
    now = _utcnow()
    build_doc = build_document(config, now)

    client = connect(config.mongo.uri, timeout_ms=BUILD_TIMEOUT_MS)
    try:
        db = client[config.mongo.database]
        db.command("ping")

        existing_names = set(db.list_collection_names())
        collection_names = [
            config.mongo.nodes,
            config.mongo.attestations,
            config.mongo.meta,
            config.mongo.quarantine,
        ]
        missing = [name for name in collection_names if name not in existing_names]

        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "database": config.mongo.database,
                "config_sha": config.config_sha,
                "collections": {
                    name: "existing" if name in existing_names else "would_create"
                    for name in collection_names
                },
                "meta": "would_write",
            }

        collection_state = ensure_collections(db, collection_names)
        meta = db[config.mongo.meta]
        existing = meta.find_one({"_id": BUILD_ID})

        if existing and existing.get("config_sha") != config.config_sha:
            if not force:
                raise RuntimeError(
                    "bary_meta build document has a different config_sha "
                    f"({existing.get('config_sha')!r} != {config.config_sha!r}). "
                    "Use --force to replace it, or use a fresh database."
                )
            # A forced config replacement must not drop the writer fence state.
            preserved = {
                key: value
                for key, value in existing.items()
                if key.startswith("write_") or key in {"generation", "ann_ready"}
            }
            meta.replace_one(
                {"_id": BUILD_ID}, {**build_doc, **preserved}, upsert=True
            )
            meta_state = "replaced"
        elif existing:
            meta.update_one(
                {"_id": BUILD_ID},
                {
                    "$set": {
                        "schema_version": config.schema_version,
                        "id_scheme": config.id_scheme,
                        "config_sha": config.config_sha,
                        "status": "s0_done",
                        "updated_at": now,
                        "source.path": str(config.source_path),
                        "store": build_doc["store"],
                        "normalization": config.normalization,
                        **{
                            f"embedding.{key}": value
                            for key, value in config.embedding.items()
                        },
                        "sketch": config.sketch,
                        "node_types": config.node_types,
                        "vector_fields": config.vector_fields,
                    },
                    "$setOnInsert": {
                        "created_at": now,
                        "source.file_sha": None,
                        "counts": dict(ZERO_COUNTS),
                    },
                },
                upsert=True,
            )
            meta_state = "updated"
        else:
            meta.insert_one(build_doc)
            meta_state = "created"

        stored = meta.find_one({"_id": BUILD_ID}, {"_id": 0})
        return {
            "ok": True,
            "dry_run": False,
            "database": config.mongo.database,
            "config_sha": config.config_sha,
            "collections": collection_state,
            "meta": meta_state,
            "meta_document": stored,
            "server_version": client.server_info().get("version"),
            "missing_before": missing,
        }
    finally:
        client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ModelMemory S0: bootstrap MongoDB collections and metadata."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to flat build config JSON (default: config/flat-v1.json).",
    )
    parser.add_argument("--uri", default=None, help="Override MongoDB URI.")
    parser.add_argument("--database", default=None, help="Override database name.")
    parser.add_argument("--source", default=None, help="Override source JSONL path.")
    parser.add_argument("--dry-run", action="store_true", help="Show actions only.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing bary_meta build document with a different config_sha.",
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(
            args.config,
            uri=args.uri,
            database=args.database,
            source_path=args.source,
        )
        with writer_session(config, operation="s0", dry_run=args.dry_run):
            result = write_build_meta(
                config, force=args.force, dry_run=args.dry_run
            )
    except (ValueError, RuntimeError, PyMongoError) as exc:
        print(f"S0 failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

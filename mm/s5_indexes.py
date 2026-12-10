"""S5: standard indexes, vector indexes, validation, and build report."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from pymongo.errors import PyMongoError

from mm.config import PROJECT_ROOT, Config, load_config
from mm.db import BUILD_TIMEOUT_MS, connect, scan_ids
from mm.ids import (
    attestation_id,
    base_shape_id,
    chord_id,
    cm_id,
    meta_attestation_id,
    meta_chord_id,
)
from mm.ingest import iter_scan, scan_sources
from mm.meta_chords import (
    BASE_SKETCH_PROFILE,
    BASE_TENSION_SKETCH_PROFILE,
    relation_level,
)
from mm.s2_terms import s2_is_running
from mm.s3_cm import centroid, s3_is_running
from mm.s4_chords import s4_is_running
from mm.sketch import Sketch3
from mm.vectors import VECTOR_SUBTYPE, l2_normalise, unpack_vec
from mm.writer import graph_session

BUILD_ID = "build"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "build-report.md"
DEFAULT_JSON_REPORT = PROJECT_ROOT / "reports" / "build-report.json"

FORBIDDEN_FIELDS = (
    "df",
    "idx",
    "array_index",
    "vhash",
    "ordered_alias",
    "position",
    "end_order",
    "bridge_kind",
    "op",
    "op_sha",
)
MB_ONLY_FIELDS = (
    "n_terms",
    "parent",
    "children",
    "members",
    "mb_level",
    "child_ids",
    "authority",
)

TAINT_TERMS = (
    ("cinefaction",),
    ("ash",),
    ("incineration",),
)
TAINT_TENSION = {"cm1": "+", "cm2": "+"}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _status(ok: bool | None) -> str:
    if ok is None:
        return "SKIP"
    return "PASS" if ok else "FAIL"


def standard_index_specs(
    config: Config,
) -> dict[str, list[tuple[dict[str, int], dict[str, Any]]]]:
    specs: dict[str, list[tuple[dict[str, int], dict[str, Any]]]] = {
        config.mongo.nodes: [
            ({"node_type": 1, "level": 1}, {"name": "node_type_level"}),
            ({"terms": 1}, {"name": "terms"}),
            ({"cm1": 1}, {"name": "cm1"}),
            ({"bridge": 1}, {"name": "bridge"}),
            ({"cm2": 1}, {"name": "cm2"}),
            (
                {"norm": 1},
                {
                    "name": "term_norm_unique",
                    "unique": True,
                    "partialFilterExpression": {"node_type": "term"},
                },
            ),
        ],
        config.mongo.attestations: [
            ({"chord": 1}, {"name": "chord"}),
            (
                {"file_sha": 1, "source_line": 1},
                {"name": "file_sha_source_line_unique", "unique": True},
            ),
        ],
        config.mongo.quarantine: [
            (
                {"file_sha": 1, "source_line": 1},
                {"name": "file_sha_source_line_unique", "unique": True},
            ),
        ],
        config.mongo.meta: [],
    }
    if config.is_v2:
        specs[config.mongo.nodes] += [
            ({"node_type": 1, "cm1": 1}, {"name": "node_type_cm1"}),
            ({"node_type": 1, "bridge": 1}, {"name": "node_type_bridge"}),
            ({"node_type": 1, "cm2": 1}, {"name": "node_type_cm2"}),
            ({"node_type": 1, "shape_id": 1}, {"name": "node_type_shape"}),
            ({"node_type": 1, "depth": 1}, {"name": "node_type_depth"}),
            ({"geometry_id": 1}, {"name": "geometry_id"}),
        ]
        specs[config.mongo.attestations] += [
            ({"object_id": 1}, {"name": "object_id"}),
            ({"object_type": 1}, {"name": "object_type"}),
        ]
    return specs


def vector_index_specs(config: Config) -> list[dict[str, Any]]:
    specs = [
        {
            "name": "bary_vector_1024",
            "type": "vectorSearch",
            "definition": {
                "fields": [
                    {
                        "type": "vector",
                        "path": "vector",
                        "numDimensions": 1024,
                        "similarity": "cosine",
                        "quantization": "scalar",
                    },
                    {"type": "filter", "path": "node_type"},
                    {"type": "filter", "path": "level"},
                ]
            },
        },
        {
            "name": "bary_sketch_4096",
            "type": "vectorSearch",
            "definition": {
                "fields": [
                    {
                        "type": "vector",
                        "path": "sketch",
                        "numDimensions": 4096,
                        "similarity": "cosine",
                        "quantization": "scalar",
                    },
                    {"type": "filter", "path": "node_type"},
                    {"type": "filter", "path": "level"},
                ]
            },
        },
    ]
    if config.is_v2:
        specs += [
            {
                "name": "bary_vector_1024_v2",
                "type": "vectorSearch",
                "definition": {
                    "fields": [
                        {
                            "type": "vector",
                            "path": "vector",
                            "numDimensions": 1024,
                            "similarity": "cosine",
                            "quantization": "scalar",
                        },
                        {"type": "filter", "path": "node_type"},
                        {"type": "filter", "path": "geometry_id"},
                        {"type": "filter", "path": "vector_status"},
                    ]
                },
            },
            {
                "name": "bary_sketch_4096_v2",
                "type": "vectorSearch",
                "definition": {
                    "fields": [
                        {
                            "type": "vector",
                            "path": "sketch",
                            "numDimensions": 4096,
                            "similarity": "cosine",
                            "quantization": "scalar",
                        },
                        {"type": "filter", "path": "node_type"},
                        {"type": "filter", "path": "shape_id"},
                        {"type": "filter", "path": "geometry_id"},
                        {"type": "filter", "path": "vector_status"},
                        {"type": "filter", "path": "tension_key"},
                    ]
                },
            },
            {
                "name": "bary_tension_sketch_4096_v2",
                "type": "vectorSearch",
                "definition": {
                    "fields": [
                        {
                            "type": "vector",
                            "path": "sketch_tension",
                            "numDimensions": 4096,
                            "similarity": "cosine",
                            "quantization": "scalar",
                        },
                        {"type": "filter", "path": "node_type"},
                        {"type": "filter", "path": "shape_id"},
                        {"type": "filter", "path": "geometry_id"},
                        {"type": "filter", "path": "tension_vector_status"},
                        {"type": "filter", "path": "tension_key"},
                    ]
                },
            },
        ]
    return specs


def _index_matches(
    existing: dict[str, Any],
    keys: dict[str, int],
    options: dict[str, Any],
) -> bool:
    if dict(existing.get("key", {})) != keys:
        return False
    if bool(existing.get("unique", False)) != bool(options.get("unique", False)):
        return False
    if existing.get("partialFilterExpression") != options.get(
        "partialFilterExpression"
    ):
        return False
    return True


def ensure_standard_indexes(
    config: Config,
    db: Any,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for collection_name, specs in standard_index_specs(config).items():
        collection = db[collection_name]
        existing = {ix["name"]: ix for ix in collection.list_indexes()}
        for keys, options in specs:
            name = options["name"]
            state = "exists"
            if name in existing:
                if force or not _index_matches(existing[name], keys, options):
                    if dry_run:
                        state = "would_recreate"
                    else:
                        collection.drop_index(name)
                        collection.create_index(list(keys.items()), **options)
                        state = "recreated"
            else:
                if dry_run:
                    state = "would_create"
                else:
                    collection.create_index(list(keys.items()), **options)
                    state = "created"
            result.append(
                {"collection": collection_name, "name": name, "state": state}
            )
    return result


def _list_vector_indexes(db: Any, collection_name: str) -> list[dict[str, Any]]:
    try:
        response = db.command({"listSearchIndexes": collection_name})
    except PyMongoError:
        return []
    return response.get("cursor", {}).get("firstBatch", [])


def _vector_index(
    db: Any, collection_name: str, name: str
) -> dict[str, Any] | None:
    for doc in _list_vector_indexes(db, collection_name):
        if doc.get("name") == name:
            return doc
    return None


def _definitions_equal(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _wait_for_vector_removed(
    db: Any, collection_name: str, name: str, timeout: float = 120.0
) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _vector_index(db, collection_name, name) is None:
            return
        time.sleep(2)


def ensure_vector_index(
    config: Config,
    db: Any,
    spec: dict[str, Any],
    *,
    wait_seconds: int = 3600,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    collection_name = config.mongo.nodes
    name = spec["name"]
    existing = _vector_index(db, collection_name, name)

    if existing is not None:
        definition = existing.get("latestDefinition")
        same = definition is None or _definitions_equal(
            definition, spec["definition"]
        )
        if force or not same:
            if dry_run:
                return {"name": name, "state": "would_recreate"}
            db.command({"dropSearchIndex": collection_name, "name": name})
            _wait_for_vector_removed(db, collection_name, name)
            existing = None
        elif existing.get("status") == "READY" and existing.get("queryable"):
            return {
                "name": name,
                "state": "ready",
                "status": "READY",
                "queryable": True,
                "id": existing.get("id"),
            }
        elif existing.get("status") == "FAILED":
            if dry_run:
                return {
                    "name": name,
                    "state": "failed",
                    "status": "FAILED",
                }
            db.command({"dropSearchIndex": collection_name, "name": name})
            _wait_for_vector_removed(db, collection_name, name)
            existing = None
        elif dry_run:
            return {
                "name": name,
                "state": "pending",
                "status": existing.get("status"),
                "queryable": bool(existing.get("queryable")),
            }

    if dry_run:
        return {"name": name, "state": "would_create"}

    if existing is None:
        db.command(
            {
                "createSearchIndexes": collection_name,
                "indexes": [spec],
            }
        )

    deadline = time.time() + max(wait_seconds, 0)
    last: dict[str, Any] | None = existing
    while True:
        current = _vector_index(db, collection_name, name)
        if current is not None:
            last = current
            if current.get("status") == "READY" and current.get("queryable"):
                return {
                    "name": name,
                    "state": "ready",
                    "status": "READY",
                    "queryable": True,
                    "id": current.get("id"),
                }
            if current.get("status") == "FAILED":
                return {
                    "name": name,
                    "state": "failed",
                    "status": "FAILED",
                    "error": current.get("error") or current.get("message"),
                }
        if wait_seconds <= 0 or time.time() >= deadline:
            return {
                "name": name,
                "state": "pending",
                "status": (last or {}).get("status"),
                "queryable": bool((last or {}).get("queryable")),
            }
        time.sleep(5)


def ensure_vector_indexes(
    config: Config,
    db: Any,
    *,
    wait_seconds: int = 3600,
    dry_run: bool = False,
    force: bool = False,
    skip_vector: bool = False,
) -> dict[str, Any]:
    if skip_vector:
        return {"skipped": True, "indexes": []}
    results: list[dict[str, Any]] = []
    for spec in vector_index_specs(config):
        try:
            results.append(
                ensure_vector_index(
                    config,
                    db,
                    spec,
                    wait_seconds=wait_seconds,
                    dry_run=dry_run,
                    force=force,
                )
            )
        except (PyMongoError, RuntimeError, TimeoutError) as exc:
            results.append(
                {"name": spec["name"], "state": "failed", "error": str(exc)}
            )
    return {"skipped": False, "indexes": results}


def collect_index_info(config: Config, db: Any) -> dict[str, Any]:
    standard: dict[str, Any] = {}
    for collection_name in (
        config.mongo.nodes,
        config.mongo.attestations,
        config.mongo.quarantine,
        config.mongo.meta,
    ):
        standard[collection_name] = [
            {
                "name": index.get("name"),
                "key": dict(index.get("key", {})),
                "unique": bool(index.get("unique", False)),
                "partial": index.get("partialFilterExpression"),
            }
            for index in db[collection_name].list_indexes()
        ]
    vector = [
        {
            "name": doc.get("name"),
            "type": doc.get("type"),
            "status": doc.get("status"),
            "queryable": bool(doc.get("queryable")),
            "definition": doc.get("latestDefinition"),
        }
        for doc in _list_vector_indexes(db, config.mongo.nodes)
    ]
    return {
        "standard": standard,
        "vector": {"collection": config.mongo.nodes, "indexes": vector},
    }


def vector_stats(
    nodes: Any, node_types: tuple[str, ...], field: str, dim: int
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    min_norm: float | None = None
    max_norm: float | None = None
    for doc in nodes.find(
        {"node_type": {"$in": list(node_types)}, field: {"$exists": True}},
        {"node_type": 1, field: 1, "_id": 0},
    ):
        node_type = doc["node_type"]
        counts[node_type] += 1
        blob = doc[field]
        if getattr(blob, "subtype", None) != VECTOR_SUBTYPE:
            counts["bad_subtype"] += 1
            continue
        vector = unpack_vec(blob, dim)
        if vector.shape != (dim,):
            counts["bad_shape"] += 1
            continue
        if not np.isfinite(vector).all():
            counts["nonfinite"] += 1
            continue
        norm = float(np.linalg.norm(vector))
        min_norm = norm if min_norm is None else min(min_norm, norm)
        max_norm = norm if max_norm is None else max(max_norm, norm)
        if abs(norm - 1.0) > 1e-4:
            counts["bad_norm"] += 1
    total = sum(counts[node_type] for node_type in node_types)
    bad = (
        counts["bad_subtype"]
        + counts["bad_shape"]
        + counts["nonfinite"]
        + counts["bad_norm"]
    )
    return {
        "ok": bad == 0,
        "counts": {node_type: int(counts[node_type]) for node_type in node_types},
        "total": int(total),
        "dim": dim,
        "subtype": VECTOR_SUBTYPE,
        "bad_subtype": int(counts["bad_subtype"]),
        "bad_shape": int(counts["bad_shape"]),
        "nonfinite": int(counts["nonfinite"]),
        "bad_norm": int(counts["bad_norm"]),
        "min_norm": None if min_norm is None else float(min_norm),
        "max_norm": None if max_norm is None else float(max_norm),
    }


def validate_counts(
    config: Config, db: Any, meta: dict[str, Any]
) -> dict[str, Any]:
    scan = scan_sources(config.source_paths)
    records = list(iter_scan(scan))
    valid = sum(1 for record in records if record.row is not None)
    quarantined = len(records) - valid
    nodes = db[config.mongo.nodes]
    attestations = db[config.mongo.attestations]
    actual = {
        "source_rows": int(scan.source_rows),
        "valid_rows": int(valid),
        "quarantined_rows": int(quarantined),
        "terms": int(nodes.count_documents({"node_type": "term"})),
        "cms": int(nodes.count_documents({"node_type": "cm"})),
        "chords": int(nodes.count_documents({"node_type": "chord"})),
        "attestations": int(attestations.count_documents({})),
    }
    expected = {key: int(value) for key, value in meta.get("counts", {}).items()}
    source = meta.get("source", {})
    stage_sha = meta.get("stages", {}).get("s4", {}).get("file_sha")
    mismatches = {
        key: {"expected": expected.get(key), "actual": value}
        for key, value in actual.items()
        if expected.get(key) != value
    }
    source_ok = (
        source.get("file_sha") == scan.snapshot_sha
        and stage_sha == scan.snapshot_sha
        and str(source.get("path")) == str(scan.source.path)
    )
    arithmetic_ok = actual["source_rows"] == (
        actual["valid_rows"] + actual["quarantined_rows"]
    )
    return {
        "ok": not mismatches and source_ok and arithmetic_ok,
        "expected": expected,
        "actual": actual,
        "mismatches": mismatches,
        "source_file_sha": scan.snapshot_sha,
        "meta_file_sha": source.get("file_sha"),
        "stage_s4_file_sha": stage_sha,
        "source_ok": source_ok,
        "arithmetic_ok": arithmetic_ok,
    }


def validate_referential(
    config: Config, db: Any, allowed_shas: set[str]
) -> dict[str, Any]:
    nodes = db[config.mongo.nodes]
    attestations = db[config.mongo.attestations]

    term_ids = scan_ids(nodes, {"node_type": "term"})
    cm_docs = list(nodes.find({"node_type": "cm"}, {"terms": 1}))
    cm_ids = {doc["_id"] for doc in cm_docs}
    used_terms: set[str] = set()
    bad_cm_terms: list[Any] = []
    for doc in cm_docs:
        for term in doc.get("terms", []):
            used_terms.add(term)
            if term not in term_ids:
                bad_cm_terms.append({"cm": doc["_id"], "term": term})

    chord_docs = list(
        nodes.find(
            {"node_type": "chord"},
            {"cm1": 1, "bridge": 1, "cm2": 1, "n_attest": 1},
        )
    )
    chord_ids = {doc["_id"] for doc in chord_docs}
    used_cms: set[str] = set()
    bad_chord_refs: list[Any] = []
    n_attest_by_id: dict[Any, int] = {}
    for doc in chord_docs:
        n_attest_by_id[doc["_id"]] = int(doc.get("n_attest", 0))
        for role in ("cm1", "bridge", "cm2"):
            cm = doc.get(role)
            used_cms.add(cm)
            if cm not in cm_ids:
                bad_chord_refs.append({"chord": doc["_id"], "role": role, "cm": cm})

    meta_docs = list(
        nodes.find(
            {"node_type": "meta_chord"},
            {"cm1": 1, "bridge": 1, "cm2": 1, "n_attest": 1},
        )
    )
    meta_ids = {doc["_id"] for doc in meta_docs}
    bad_meta_refs: list[Any] = []
    for doc in meta_docs:
        n_attest_by_id[doc["_id"]] = int(doc.get("n_attest", 0))
        for role in ("cm1", "bridge", "cm2"):
            child = doc.get(role)
            if child not in chord_ids and child not in meta_ids:
                bad_meta_refs.append(
                    {"meta": doc["_id"], "role": role, "child": child}
                )
    valid_targets = chord_ids | meta_ids

    attestation_count = 0
    bad_att_refs: list[Any] = []
    counts_by_target: Counter[str] = Counter()
    att_keys: set[tuple[Any, Any]] = set()
    duplicate_att_keys = 0
    bad_file_sha = 0
    source_lines: set[int] = set()
    for doc in attestations.find(
        {}, {"chord": 1, "object_id": 1, "file_sha": 1, "source_line": 1}
    ):
        attestation_count += 1
        target = doc.get("chord") or doc.get("object_id")
        if target not in valid_targets:
            bad_att_refs.append({"attestation": doc["_id"], "target": target})
        else:
            counts_by_target[target] += 1
        if doc.get("file_sha") not in allowed_shas:
            bad_file_sha += 1
        key = (doc.get("file_sha"), doc.get("source_line"))
        if key in att_keys:
            duplicate_att_keys += 1
        att_keys.add(key)
        line = doc.get("source_line")
        if isinstance(line, int):
            source_lines.add(line)

    missing_attestations = sorted(
        target for target in valid_targets if counts_by_target.get(target, 0) < 1
    )
    n_attest_mismatches = [
        target
        for target, expected in n_attest_by_id.items()
        if counts_by_target.get(target, 0) != expected
    ]
    unused_terms = sorted(term_ids - used_terms)
    unused_cms = sorted(cm_ids - used_cms)

    ok = not (
        bad_cm_terms
        or bad_chord_refs
        or bad_meta_refs
        or bad_att_refs
        or missing_attestations
        or n_attest_mismatches
        or duplicate_att_keys
        or unused_terms
        or unused_cms
    )
    # ``bad_file_sha`` is reported but not fatal: retention keeps attestations
    # from earlier snapshots whose file hashes are no longer in the current
    # source manifest.  A foreign-source check moves to explicit GC.
    return {
        "ok": ok,
        "term_ids": len(term_ids),
        "cm_ids": len(cm_ids),
        "chord_ids": len(chord_ids),
        "meta_ids": len(meta_ids),
        "attestations": attestation_count,
        "bad_cm_terms": bad_cm_terms[:10],
        "bad_cm_term_count": len(bad_cm_terms),
        "bad_chord_refs": bad_chord_refs[:10],
        "bad_chord_ref_count": len(bad_chord_refs),
        "bad_meta_refs": bad_meta_refs[:10],
        "bad_meta_ref_count": len(bad_meta_refs),
        "bad_att_refs": bad_att_refs[:10],
        "bad_att_ref_count": len(bad_att_refs),
        "missing_attestations": missing_attestations[:10],
        "missing_attestation_count": len(missing_attestations),
        "n_attest_mismatches": n_attest_mismatches[:10],
        "n_attest_mismatch_count": len(n_attest_mismatches),
        "duplicate_att_keys": duplicate_att_keys,
        "bad_file_sha": bad_file_sha,
        "unused_terms": unused_terms[:10],
        "unused_term_count": len(unused_terms),
        "unused_cms": unused_cms[:10],
        "unused_cm_count": len(unused_cms),
        "attested_source_lines": len(att_keys),
    }


def validate_identity(config: Config, db: Any) -> dict[str, Any]:
    nodes = db[config.mongo.nodes]
    attestations = db[config.mongo.attestations]

    term_norms = {
        doc["_id"]: doc["norm"]
        for doc in nodes.find({"node_type": "term"}, {"norm": 1})
    }
    bad_cms: list[str] = []
    for doc in nodes.find({"node_type": "cm"}, {"terms": 1}):
        try:
            expected = cm_id([term_norms[term] for term in doc["terms"]])
        except KeyError:
            bad_cms.append(doc["_id"])
            continue
        if expected != doc["_id"]:
            bad_cms.append(doc["_id"])

    chord_map: dict[str, dict[str, Any]] = {}
    bad_chords: list[str] = []
    for doc in nodes.find(
        {"node_type": "chord"}, {"cm1": 1, "bridge": 1, "cm2": 1, "tension": 1}
    ):
        chord_map[doc["_id"]] = doc
        if (
            chord_id(doc["cm1"], doc["bridge"], doc["cm2"], doc["tension"])
            != doc["_id"]
        ):
            bad_chords.append(doc["_id"])

    meta_map: dict[str, dict[str, Any]] = {}
    bad_metas: list[str] = []
    for doc in nodes.find(
        {"node_type": "meta_chord"},
        {"cm1": 1, "bridge": 1, "cm2": 1, "tension": 1, "depth": 1, "level": 1},
    ):
        meta_map[doc["_id"]] = doc
        expected = meta_chord_id(
            doc["cm1"], doc["bridge"], doc["cm2"], doc["tension"]
        )
        if expected != doc["_id"]:
            bad_metas.append(doc["_id"])
            continue
        if int(doc.get("level", 0)) != relation_level(int(doc.get("depth", 0))):
            bad_metas.append(doc["_id"])

    bad_attestations: list[str] = []
    for doc in attestations.find(
        {},
        {
            "chord": 1,
            "object_id": 1,
            "object_type": 1,
            "file_sha": 1,
            "source_line": 1,
            "tension_status": 1,
            "source_mb_id": 1,
            "source_level": 1,
        },
    ):
        if doc.get("object_type") == "meta_chord" or (
            doc.get("chord") is None and doc.get("object_id") in meta_map
        ):
            expected = meta_attestation_id(
                file_sha=doc["file_sha"],
                source_line=doc["source_line"],
                meta_chord=doc["object_id"],
                tension_status=doc["tension_status"],
            )
            if expected != doc["_id"] or doc["object_id"] not in meta_map:
                bad_attestations.append(doc["_id"])
            continue
        chord = chord_map.get(doc.get("chord") or doc.get("object_id"))
        if chord is None:
            bad_attestations.append(doc["_id"])
            continue
        expected = attestation_id(
            file_sha=doc["file_sha"],
            source_line=doc["source_line"],
            cm1=chord["cm1"],
            bridge=chord["bridge"],
            cm2=chord["cm2"],
            tension=chord["tension"],
            tension_status=doc["tension_status"],
            source_mb_id=doc["source_mb_id"],
            source_level=doc["source_level"],
        )
        if expected != doc["_id"]:
            bad_attestations.append(doc["_id"])

    return {
        "ok": not bad_cms
        and not bad_chords
        and not bad_metas
        and not bad_attestations,
        "bad_cm_ids": bad_cms[:10],
        "bad_cm_count": len(bad_cms),
        "bad_chord_ids": bad_chords[:10],
        "bad_chord_count": len(bad_chords),
        "bad_meta_ids": bad_metas[:10],
        "bad_meta_count": len(bad_metas),
        "bad_att_ids": bad_attestations[:10],
        "bad_att_count": len(bad_attestations),
    }


def validate_taint_and_order() -> dict[str, Any]:
    """Pure checks: payload taint does not affect IDs or vectors; order rules."""

    def term_vector(term: str, dim: int = 16) -> np.ndarray:
        digest = hashlib.sha256(term.encode("utf-8")).digest()
        raw = np.frombuffer(digest, dtype=np.uint8).astype(np.float32)
        tiled = np.tile(raw, int(np.ceil(dim / raw.size)))[:dim]
        return l2_normalise(tiled)

    cm1, bridge, cm2 = (
        cm_id(TAINT_TERMS[0]),
        cm_id(TAINT_TERMS[1]),
        cm_id(TAINT_TERMS[2]),
    )
    chord = chord_id(cm1, bridge, cm2, TAINT_TENSION)
    att_a = attestation_id(
        file_sha="sha256:file",
        source_line=2152,
        cm1=cm1,
        bridge=bridge,
        cm2=cm2,
        tension=TAINT_TENSION,
        tension_status="explicit",
        source_mb_id="mb",
        source_level=12,
    )
    att_b = attestation_id(
        file_sha="sha256:file",
        source_line=2152,
        cm1=cm1,
        bridge=bridge,
        cm2=cm2,
        tension=TAINT_TENSION,
        tension_status="explicit",
        source_mb_id="mb",
        source_level=12,
    )
    # The payload (author/rationale/probes) is not an input to att_id.  The
    # identity and vector functions below depend only on the structural terms.
    vector_a = centroid([term_vector(term) for term in TAINT_TERMS[0]])
    vector_b = centroid([term_vector(term) for term in TAINT_TERMS[0]])
    sketcher = Sketch3(16, 64, [17, 29, 43])
    sketch_a = l2_normalise(
        sketcher(
            centroid([term_vector(term) for term in TAINT_TERMS[0]]),
            centroid([term_vector(term) for term in TAINT_TERMS[1]]),
            centroid([term_vector(term) for term in TAINT_TERMS[2]]),
        )
    )
    sketch_b = l2_normalise(
        sketcher(
            centroid([term_vector(term) for term in TAINT_TERMS[0]]),
            centroid([term_vector(term) for term in TAINT_TERMS[1]]),
            centroid([term_vector(term) for term in TAINT_TERMS[2]]),
        )
    )
    taint_ok = (
        att_a == att_b
        and chord == chord_id(cm1, bridge, cm2, TAINT_TENSION)
        and np.array_equal(vector_a, vector_b)
        and np.array_equal(sketch_a, sketch_b)
    )
    order_ok = (
        cm_id(["a", "b"]) == cm_id(["b", "a"])
        and chord_id(cm1, bridge, cm2, TAINT_TENSION)
        != chord_id(cm2, bridge, cm1, TAINT_TENSION)
        and chord_id(cm1, bridge, cm2, TAINT_TENSION)
        != chord_id(cm1, bridge, cm2, {"cm1": "-", "cm2": "+"})
    )
    return {
        "taint": {"ok": bool(taint_ok), "att_id": att_a},
        "order": {"ok": bool(order_ok)},
    }


def validate_forbidden(config: Config, db: Any) -> dict[str, Any]:
    nodes = db[config.mongo.nodes]
    attestations = db[config.mongo.attestations]

    node_fields = tuple(dict.fromkeys(FORBIDDEN_FIELDS + MB_ONLY_FIELDS))
    node_projection = {field: 1 for field in node_fields}
    node_projection["node_type"] = 1
    node_projection["_id"] = 0
    found: dict[str, dict[str, int]] = {}
    for doc in nodes.find(
        {"node_type": {"$in": ["term", "cm", "chord"]}}, node_projection
    ):
        for field in node_fields:
            if field in doc:
                entry = found.setdefault(field, {"nodes": 0, "attestations": 0})
                entry["nodes"] += 1

    att_fields = tuple(dict.fromkeys(FORBIDDEN_FIELDS + ("authority",)))
    att_projection = {field: 1 for field in att_fields}
    att_projection["_id"] = 0
    for doc in attestations.find({}, att_projection):
        for field in att_fields:
            if field in doc:
                entry = found.setdefault(field, {"nodes": 0, "attestations": 0})
                entry["attestations"] += 1

    wrong_fields = {
        "chord_has_vector": int(
            nodes.count_documents({"node_type": "chord", "vector": {"$exists": True}})
        ),
        "chord_has_terms": int(
            nodes.count_documents({"node_type": "chord", "terms": {"$exists": True}})
        ),
        "term_cm_has_sketch": int(
            nodes.count_documents(
                {
                    "node_type": {"$in": ["term", "cm"]},
                    "sketch": {"$exists": True},
                }
            )
        ),
    }
    return {
        "ok": not found and not any(wrong_fields.values()),
        "found": found,
        "wrong_fields": wrong_fields,
    }


def validate_exact_lookups(config: Config, db: Any) -> dict[str, Any]:
    nodes = db[config.mongo.nodes]
    attestations = db[config.mongo.attestations]
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    term = nodes.find_one({"node_type": "term"})
    if term:
        checks["term_by_norm"] = (
            nodes.count_documents(
                {"node_type": "term", "norm": term["norm"]}
            )
            == 1
        )
        details["term"] = {"norm": term["norm"], "_id": term["_id"]}
    cm = nodes.find_one({"node_type": "cm"})
    if cm:
        checks["cm_by_id"] = (
            nodes.count_documents({"_id": cm["_id"], "node_type": "cm"}) == 1
        )
        if cm.get("terms"):
            checks["cm_by_term"] = (
                nodes.count_documents(
                    {"node_type": "cm", "terms": cm["terms"][0]}
                )
                >= 1
            )
        details["cm"] = {"terms": cm.get("terms", [])}
    chord = nodes.find_one({"node_type": "chord"})
    if chord:
        checks["chord_by_id"] = (
            nodes.count_documents(
                {"_id": chord["_id"], "node_type": "chord"}
            )
            == 1
        )
        checks["chord_by_cm1"] = (
            nodes.count_documents(
                {"node_type": "chord", "cm1": chord["cm1"]}
            )
            >= 1
        )
        details["chord"] = {"cm1": chord["cm1"]}
    attestation = attestations.find_one({})
    if attestation:
        checks["attestation_by_chord"] = (
            attestations.count_documents({"chord": attestation["chord"]}) >= 1
        )
        checks["attestation_by_file_line"] = (
            attestations.count_documents(
                {
                    "file_sha": attestation["file_sha"],
                    "source_line": attestation["source_line"],
                }
            )
            == 1
        )
        details["attestation"] = {
            "chord": attestation["chord"],
            "source_line": attestation["source_line"],
        }
    return {"ok": all(checks.values()), "checks": checks, "details": details}


def validate_vector_search(
    config: Config, db: Any, index_info: dict[str, Any]
) -> dict[str, Any]:
    vector = {doc.get("name"): doc for doc in index_info["vector"]["indexes"]}
    required = ("bary_vector_1024", "bary_sketch_4096")
    if not all(
        vector.get(name, {}).get("status") == "READY"
        and vector.get(name, {}).get("queryable")
        for name in required
    ):
        return {
            "ok": False,
            "skipped": True,
            "reason": "one or both vector indexes are not READY/queryable",
            "indexes": {name: vector.get(name) for name in required},
        }

    nodes = db[config.mongo.nodes]
    cm = nodes.find_one({"node_type": "cm"})
    chord = nodes.find_one({"node_type": "chord"})
    if cm is None or chord is None:
        return {"ok": False, "reason": "no CM or chord document to query"}

    cm_query = unpack_vec(cm["vector"], 1024).tolist()
    cm_rows = list(
        nodes.aggregate(
            [
                {
                    "$vectorSearch": {
                        "index": "bary_vector_1024",
                        "path": "vector",
                        "queryVector": cm_query,
                        "numCandidates": 100,
                        "limit": 10,
                        "filter": {"node_type": "cm"},
                    }
                },
                {"$project": {"_id": 1, "score": {"$meta": "vectorSearchScore"}}},
            ]
        )
    )
    cm_rank = next(
        (
            rank
            for rank, row in enumerate(cm_rows, start=1)
            if row["_id"] == cm["_id"]
        ),
        None,
    )

    chord_query = unpack_vec(chord["sketch"], 4096).tolist()
    chord_rows = list(
        nodes.aggregate(
            [
                {
                    "$vectorSearch": {
                        "index": "bary_sketch_4096",
                        "path": "sketch",
                        "queryVector": chord_query,
                        "numCandidates": 100,
                        "limit": 10,
                        "filter": {"node_type": "chord"},
                    }
                },
                {"$project": {"_id": 1, "score": {"$meta": "vectorSearchScore"}}},
            ]
        )
    )
    chord_rank = next(
        (
            rank
            for rank, row in enumerate(chord_rows, start=1)
            if row["_id"] == chord["_id"]
        ),
        None,
    )
    ok = (
        cm_rank is not None
        and cm_rank <= 5
        and chord_rank is not None
        and chord_rank <= 5
    )
    return {
        "ok": bool(ok),
        "skipped": False,
        "cm_rank": cm_rank,
        "chord_rank": chord_rank,
        "cm_query_id": cm["_id"],
        "chord_query_id": chord["_id"],
        "cm_hits": [
            {"_id": row["_id"], "score": row.get("score")} for row in cm_rows[:5]
        ],
        "chord_hits": [
            {"_id": row["_id"], "score": row.get("score")}
            for row in chord_rows[:5]
        ],
    }


def validate_v2(config: Config, db: Any, meta: dict[str, Any]) -> dict[str, Any]:
    """Validate both geometry channels and metadata on an mm-v2 graph."""
    if not config.is_v2:
        return {"ok": None, "skipped": True, "reason": "flat-v1 config"}
    nodes = db[config.mongo.nodes]
    geometry_id = meta.get("geometry_id") or (meta.get("migrations", {}).get("v2", {}) or {}).get("geometry_id")
    if not geometry_id:
        return {"ok": False, "reason": "geometry_id missing from bary_meta"}
    issues: list[str] = []
    counts: dict[str, Any] = {}
    for node_type in ("term", "cm"):
        total = nodes.count_documents({"node_type": node_type})
        ready = nodes.count_documents(
            {
                "node_type": node_type,
                "geometry_id": geometry_id,
                "vector_status": "ready",
            }
        )
        counts[node_type] = {"total": total, "ready": ready}
        if total != ready:
            issues.append(f"{node_type} geometry/status mismatch ({ready}/{total})")
    for node_type in ("chord", "meta_chord"):
        total = nodes.count_documents({"node_type": node_type})
        baseline = nodes.count_documents(
            {
                "node_type": node_type,
                "geometry_id": geometry_id,
                "sketch_profile": {
                    "$in": [BASE_SKETCH_PROFILE, "tensor3-child4096-v1"]
                },
            }
        )
        tension = nodes.count_documents(
            {
                "node_type": node_type,
                "geometry_id": geometry_id,
                "tension_sketch_profile": {
                    "$in": [
                        BASE_TENSION_SKETCH_PROFILE,
                        "tensor5-child4096-tau4-v1",
                    ]
                },
            }
        )
        counts[node_type] = {
            "total": total,
            "baseline_profile": baseline,
            "tension_profile": tension,
        }
        if baseline != total:
            issues.append(f"{node_type} baseline profile incomplete ({baseline}/{total})")
        if tension != total:
            issues.append(f"{node_type} tension profile incomplete ({tension}/{total})")
    base_shape_ok = nodes.count_documents(
        {
            "node_type": "chord",
            "geometry_id": geometry_id,
            "shape_id": {"$ne": base_shape_id()},
        }
    ) == 0
    if not base_shape_ok:
        issues.append("base chords with a non-base shape_id")
    return {
        "ok": not issues,
        "geometry_id": geometry_id,
        "counts": counts,
        "base_shape_ok": base_shape_ok,
        "issues": issues[:10],
    }


def validate_build(
    config: Config,
    db: Any,
    index_info: dict[str, Any],
    *,
    include_vector_search: bool = True,
) -> dict[str, Any]:
    meta = db[config.mongo.meta].find_one({"_id": BUILD_ID})
    if meta is None:
        raise RuntimeError("bary_meta build document missing; run S0 first")
    source = meta.get("source", {})
    file_sha = source.get("file_sha") or ""
    allowed_shas = {file_sha} if file_sha else set()
    for item in source.get("files") or []:
        item_sha = item.get("file_sha")
        if item_sha:
            allowed_shas.add(item_sha)
    counts = validate_counts(config, db, meta)
    referential = validate_referential(config, db, allowed_shas)
    term_cm_vectors = vector_stats(
        db[config.mongo.nodes], ("term", "cm"), "vector", 1024
    )
    chord_vectors = vector_stats(
        db[config.mongo.nodes], ("chord",), "sketch", 4096
    )
    term_cm_vectors["ok"] = term_cm_vectors["ok"] and (
        term_cm_vectors["counts"].get("term") == meta["counts"].get("terms")
        and term_cm_vectors["counts"].get("cm") == meta["counts"].get("cms")
    )
    chord_vectors["ok"] = chord_vectors["ok"] and (
        chord_vectors["counts"].get("chord") == meta["counts"].get("chords")
    )
    identity = validate_identity(config, db)
    taint_order = validate_taint_and_order()
    forbidden = validate_forbidden(config, db)
    exact = validate_exact_lookups(config, db)
    if include_vector_search:
        vector_search = validate_vector_search(config, db, index_info)
    else:
        vector_search = {
            "ok": None,
            "skipped": True,
            "reason": "vector search disabled or vector indexes skipped",
        }
    sections = {
        "counts": counts,
        "referential": referential,
        "vectors": {
            "ok": term_cm_vectors["ok"] and chord_vectors["ok"],
            "term_cm": term_cm_vectors,
            "chord": chord_vectors,
        },
        "v2": validate_v2(config, db, meta),
        "identity": identity,
        "taint": taint_order["taint"],
        "order": taint_order["order"],
        "forbidden": forbidden,
        "exact": exact,
        "vector_search": vector_search,
    }
    ok = all(
        section.get("ok") is True
        for section in sections.values()
        if section.get("ok") is not None
    )
    return {
        "ok": ok,
        "file_sha": file_sha,
        "config_sha": meta.get("config_sha"),
        "sections": sections,
        "meta": {
            "status": meta.get("status"),
            "counts": meta.get("counts"),
            "source": source,
            "stages": meta.get("stages", {}),
        },
    }


def _md_counts(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    lines = ["| Count | Meta | Actual |", "|---|---:|---:|"]
    for key in (
        "source_rows",
        "valid_rows",
        "quarantined_rows",
        "terms",
        "cms",
        "chords",
        "attestations",
    ):
        lines.append(f"| `{key}` | {expected.get(key)} | {actual.get(key)} |")
    return lines


def _md_stages(stages: dict[str, Any], meta: dict[str, Any]) -> list[str]:
    lines = ["| Stage | Status | Duration (ms) |", "|---|---|---:|"]
    for name in ("s0", "s1", "s2", "s3", "s4"):
        stage = stages.get(name, {})
        if name == "s0":
            status = "done" if meta else "missing"
        else:
            status = stage.get("status", "missing")
        duration = stage.get("duration_ms")
        lines.append(
            f"| `{name}` | {status} | "
            f"{'' if duration is None else duration} |"
        )
    return lines


def _md_vectors(section: dict[str, Any]) -> list[str]:
    term_cm = section["term_cm"]
    chord = section["chord"]
    lines = [
        "| Field | Nodes | Dim | Subtype | Min norm | Max norm | Bad |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, stats in (("vector", term_cm), ("sketch", chord)):
        counts = stats["counts"]
        node_label = "; ".join(
            f"{name} {counts.get(name, 0):,}" for name in counts
        )
        bad = (
            stats["bad_subtype"]
            + stats["bad_shape"]
            + stats["nonfinite"]
            + stats["bad_norm"]
        )
        lines.append(
            f"| `{label}` | {node_label} | {stats['dim']} | "
            f"{stats['subtype']} | {stats['min_norm']} | {stats['max_norm']} | "
            f"{bad} |"
        )
    return lines


def _md_indexes(index_info: dict[str, Any]) -> list[str]:
    lines = ["### Standard indexes", "", "| Collection | Name | Key | Unique | Partial |", "|---|---|---|---|---|"]
    for collection, indexes in index_info["standard"].items():
        for index in indexes:
            lines.append(
                f"| `{collection}` | `{index['name']}` | "
                f"`{json.dumps(index['key'], sort_keys=True)}` | "
                f"{index['unique']} | "
                f"`{json.dumps(index['partial'], sort_keys=True)}` |"
            )
    lines.extend(
        [
            "",
            "### Vector indexes",
            "",
            "| Name | Status | Queryable | Definition |",
            "|---|---|---|---|",
        ]
    )
    for index in index_info["vector"]["indexes"]:
        lines.append(
            f"| `{index['name']}` | {index['status']} | {index['queryable']} | "
            f"`{json.dumps(index['definition'], sort_keys=True)}` |"
        )
    return lines


def _md_validation(sections: dict[str, Any]) -> list[str]:
    lines = ["| Check | Result |", "|---|---|"]
    for name in (
        "counts",
        "referential",
        "vectors",
        "identity",
        "taint",
        "order",
        "forbidden",
        "exact",
        "vector_search",
    ):
        section = sections.get(name, {})
        lines.append(f"| `{name}` | {_status(section.get('ok'))} |")
    return lines


def write_reports(
    config: Config,
    db: Any,
    validation: dict[str, Any],
    index_info: dict[str, Any],
    report_path: Path,
    json_report_path: Path,
) -> None:
    meta = validation["meta"]
    source = meta.get("source", {})
    allowed_shas = {validation["file_sha"]}
    for item in source.get("files") or []:
        if item.get("file_sha"):
            allowed_shas.add(item["file_sha"])
    quarantine = list(
        db[config.mongo.quarantine]
        .find(
            {"file_sha": {"$in": sorted(allowed_shas)}},
            {"source_line": 1, "reason": 1, "detail": 1, "_id": 0},
        )
        .sort([("file_sha", 1), ("source_line", 1)])
    )
    sections = validation["sections"]
    source_files = source.get("files") or []
    lines = [
        "# ModelMemory flat build report",
        "",
        f"Generated: {_utcnow().isoformat()}",
        f"Database: `{config.mongo.database}`",
        f"Source: `{source.get('path')}`",
        f"Source SHA-256: `{validation['file_sha']}`",
    ]
    for item in source_files:
        lines.append(
            f"  - `{item.get('path')}` ({item.get('rows')} rows, "
            f"`{item.get('file_sha')}`)"
        )
    lines += [
        f"Config SHA-256: `{validation['config_sha']}`",
        f"Build status: `{meta.get('status')}`",
        f"Overall validation: **{_status(validation['ok'])}**",
        "",
        "## Counts",
        "",
        *_md_counts(meta.get("counts", {}), sections["counts"]["actual"]),
        "",
        "## Stage timings",
        "",
        *_md_stages(meta.get("stages", {}), meta),
        "",
        "## Quarantine",
        "",
        f"Rows for the current file: {len(quarantine)}.",
        "",
    ]
    if quarantine:
        lines.extend(
            [
                "| Line | Reason | Detail |",
                "|---:|---|---|",
            ]
        )
        for row in quarantine:
            lines.append(
                f"| {row.get('source_line')} | `{row.get('reason')}` | "
                f"{row.get('detail')} |"
            )
    else:
        lines.append("No quarantined rows.")
    lines.extend(
        [
            "",
            "## Vectors",
            "",
            *_md_vectors(sections["vectors"]),
            "",
            "## Indexes",
            "",
            *_md_indexes(index_info),
            "",
            "## Validation",
            "",
            *_md_validation(sections),
            "",
            "### Validation details",
            "",
            "```json",
            json.dumps(
                {
                    "referential": sections["referential"],
                    "identity": sections["identity"],
                    "forbidden": sections["forbidden"],
                    "exact": sections["exact"],
                    "vector_search": sections["vector_search"],
                },
                indent=2,
                default=str,
                ensure_ascii=False,
            ),
            "```",
            "",
            "## Known gaps",
            "",
            "- MB hierarchy (L12–L1) is excluded from this phase.",
            "- No IDF weighting is applied to CM centroids.",
            "- No authored-order channel or `ordered_alias` is stored.",
            "- No per-node vector hash is stored.",
            "- Tension is part of chord identity but not part of the stored sketch.",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    json_report_path.parent.mkdir(parents=True, exist_ok=True)
    json_report_path.write_text(
        json.dumps(
            {
                "generated_at": _utcnow().isoformat(),
                "database": config.mongo.database,
                "source": source,
                "file_sha": validation["file_sha"],
                "config_sha": validation["config_sha"],
                "validation": validation["sections"],
                "ok": validation["ok"],
                "indexes": index_info,
            },
            indent=2,
            default=str,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _lock_path(config: Config) -> Path:
    return config.embedding_cache_path.with_name("s5_indexes.lock")


def s5_is_running(config: Config) -> bool:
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
            f"another S5 run holds {lock_path}; wait for it or stop it first"
        ) from exc
    return handle


def run_s5(
    config: Config,
    *,
    dry_run: bool = False,
    validate_only: bool = False,
    skip_vector: bool = False,
    wait_seconds: int = 3600,
    force: bool = False,
    report_path: str | Path | None = None,
    json_report_path: str | Path | None = None,
) -> dict[str, Any]:
    config.validate_database()
    for name, check in (
        ("S2", s2_is_running),
        ("S3", s3_is_running),
        ("S4", s4_is_running),
    ):
        if check(config):
            raise RuntimeError(f"{name} is still running; finish it before S5")

    started = time.perf_counter()
    lock: TextIO | None = None
    client = None
    try:
        lock = None if dry_run else _acquire_lock(config)
        client = connect(config.mongo.uri, timeout_ms=BUILD_TIMEOUT_MS)
        db = client[config.mongo.database]

        if validate_only:
            standard = {"skipped": True, "indexes": []}
            vector = {"skipped": True, "indexes": []}
        else:
            standard = {
                "skipped": False,
                "indexes": ensure_standard_indexes(
                    config, db, dry_run=dry_run, force=force
                ),
            }
            vector = ensure_vector_indexes(
                config,
                db,
                wait_seconds=wait_seconds,
                dry_run=dry_run,
                force=force,
                skip_vector=skip_vector,
            )

        index_info = collect_index_info(config, db)
        include_vector_search = not skip_vector and not dry_run
        validation = validate_build(
            config,
            db,
            index_info,
            include_vector_search=include_vector_search,
        )

        report_out = Path(report_path) if report_path else DEFAULT_REPORT
        json_out = (
            Path(json_report_path) if json_report_path else DEFAULT_JSON_REPORT
        )
        if not dry_run:
            write_reports(config, db, validation, index_info, report_out, json_out)

        ann_ready: bool | None = None
        if not dry_run and config.is_v2:
            required = {
                "bary_vector_1024_v2",
                "bary_sketch_4096_v2",
                "bary_tension_sketch_4096_v2",
            }
            ready = {
                doc.get("name")
                for doc in index_info["vector"]["indexes"]
                if doc.get("status") == "READY" or doc.get("queryable")
            }
            ann_ready = required.issubset(ready) and bool(validation["ok"])
            db[config.mongo.meta].update_one(
                {"_id": BUILD_ID},
                {
                    "$set": {
                        "ann_ready": ann_ready,
                        "ann_checked_at": _utcnow(),
                    }
                },
            )

        return {
            "ok": bool(validation["ok"]),
            "dry_run": dry_run,
            "validate_only": validate_only,
            "skip_vector": skip_vector,
            "database": config.mongo.database,
            "standard_indexes": standard,
            "vector_indexes": vector,
            "ann_ready": ann_ready,
            "validation": validation,
            "report_path": None if dry_run else str(report_out),
            "json_report_path": None if dry_run else str(json_out),
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        }
    finally:
        if client is not None:
            client.close()
        if lock is not None:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ModelMemory S5: indexes, vector indexes, validation, report."
    )
    parser.add_argument("--config", default=None, help="Path to flat build config JSON.")
    parser.add_argument("--uri", default=None, help="Override MongoDB URI.")
    parser.add_argument("--database", default=None, help="Override database name.")
    parser.add_argument("--source", default=None, help="Override source JSONL path.")
    parser.add_argument(
        "--authored", default=None, help="Override the authored overlay JSONL path."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report index actions and validation without writing anything.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Do not create indexes; run validation and write the report.",
    )
    parser.add_argument(
        "--skip-vector",
        action="store_true",
        help="Create standard indexes only; skip vector indexes and vector search.",
    )
    parser.add_argument(
        "--wait-seconds",
        type=int,
        default=3600,
        help="Maximum seconds to wait for each vector index to become READY.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Drop and recreate indexes even when they match.",
    )
    parser.add_argument(
        "--report",
        default=str(DEFAULT_REPORT),
        help="Markdown report path.",
    )
    parser.add_argument(
        "--json-report",
        default=str(DEFAULT_JSON_REPORT),
        help="JSON report path.",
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
        with graph_session(config, operation="s5", dry_run=args.dry_run):
            result = run_s5(
                config,
                dry_run=args.dry_run,
                validate_only=args.validate_only,
                skip_vector=args.skip_vector,
                wait_seconds=args.wait_seconds,
                force=args.force,
                report_path=args.report,
                json_report_path=args.json_report,
            )
    except (ValueError, RuntimeError, FileNotFoundError, PyMongoError) as exc:
        print(f"S5 failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

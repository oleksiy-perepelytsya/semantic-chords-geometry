"""Mongo-backed relation reader, exact oracle, and bounded traversal (plan §7).

The reader exposes only the fields the scorer needs.  Vector lookups are
batch-loaded so an exact scan does not issue one query per CM or per sketch.
"""

from __future__ import annotations

from typing import Any, Iterable, Iterator

import numpy as np

from mm.ids import base_shape_id
from mm.similarity import (
    BRIDGE_ONLY,
    DEFAULT_WEIGHTS,
    EXACT_STATE,
    IGNORE,
    ROLE_ADDITIVE,
    SCORE_VERSION,
    TENSION_FACTOR_PRODUCT,
    TENSION_SKETCH_COSINE,
    TENSOR_PRODUCT,
    SKETCH_COSINE,
    RelationRef,
    RelationScorer,
    factor_product,
    role_additive,
    evaluate_tension,
)
from mm.vectors import VECTOR_SUBTYPE, unpack_vec

RELATION_TYPES = ("chord", "meta_chord")
REL_PROJECTION = {
    "_id": 1,
    "node_type": 1,
    "composition": 1,
    "cm1": 1,
    "bridge": 1,
    "cm2": 1,
    "shape_id": 1,
    "depth": 1,
    "level": 1,
    "tension": 1,
    "tension_key": 1,
    "geometry_id": 1,
    "vector_status": 1,
    "tension_vector_status": 1,
    "n_attest": 1,
    "theory_of_mind": 1,
}
CM_PROJECTION = {"_id": 1, "terms": 1, "vector": 1}
VECTOR_CHUNK = 2_000
PAGE_SIZE = 2_000


class RelationSearchError(RuntimeError):
    pass


def _as_ref(doc: dict[str, Any]) -> RelationRef:
    return RelationRef(
        node_type=doc["node_type"],
        cm1=doc["cm1"],
        bridge=doc["bridge"],
        cm2=doc["cm2"],
        shape_id=doc.get("shape_id") or base_shape_id(),
        depth=int(doc.get("depth", 0)),
        tension=doc.get("tension"),
        id=doc["_id"],
    )


class MongoRelationReader:
    """Batch-loading reader for the recursive scorer."""

    def __init__(self, nodes: Any, *, dim: int, m: int) -> None:
        self.nodes = nodes
        self.dim = int(dim)
        self.m = int(m)
        self._nodes: dict[str, RelationRef | None] = {}
        self._cm: dict[str, np.ndarray] = {}
        self._sketch: dict[tuple[str, str], np.ndarray] = {}
        self.missing_cms: set[str] = set()

    # -- node refs -----------------------------------------------------------

    def get_node(self, relation_id: str) -> RelationRef | None:
        if relation_id in self._nodes:
            return self._nodes[relation_id]
        doc = self.nodes.find_one(
            {"_id": relation_id, "node_type": {"$in": list(RELATION_TYPES)}},
            REL_PROJECTION,
        )
        ref = _as_ref(doc) if doc else None
        self._nodes[relation_id] = ref
        return ref

    # -- CM vectors ----------------------------------------------------------

    def register_virtual_cm(self, cm_id: str, vector: np.ndarray) -> None:
        self._cm[cm_id] = np.asarray(vector, dtype=np.float32)

    def preload_cms(self, cm_ids: Iterable[str]) -> None:
        missing = sorted({c for c in cm_ids if c and c not in self._cm})
        for start in range(0, len(missing), VECTOR_CHUNK):
            chunk = missing[start : start + VECTOR_CHUNK]
            for doc in self.nodes.find(
                {"_id": {"$in": chunk}, "node_type": "cm"}, CM_PROJECTION
            ):
                blob = doc.get("vector")
                if blob is None or getattr(blob, "subtype", None) != VECTOR_SUBTYPE:
                    self.missing_cms.add(doc["_id"])
                    continue
                vector = unpack_vec(blob, self.dim)
                if not np.isfinite(vector).all():
                    self.missing_cms.add(doc["_id"])
                    continue
                self._cm[doc["_id"]] = vector

    def cm_vector(self, cm_id: str) -> np.ndarray | None:
        if cm_id not in self._cm:
            self.preload_cms([cm_id])
        return self._cm.get(cm_id)

    def cm_map(self) -> dict[str, np.ndarray]:
        return self._cm

    def cm_cosine(self, cm_x: str, cm_y: str) -> float:
        if cm_x == cm_y:
            return 1.0
        left = self.cm_vector(cm_x)
        right = self.cm_vector(cm_y)
        if left is None or right is None:
            return 0.0
        return float(np.dot(left, right))

    # -- stored unit sketches ------------------------------------------------

    def preload_sketches(self, rel_ids: Iterable[str], field: str) -> None:
        missing = sorted({r for r in rel_ids if r and (r, field) not in self._sketch})
        for start in range(0, len(missing), VECTOR_CHUNK):
            chunk = missing[start : start + VECTOR_CHUNK]
            for doc in self.nodes.find(
                {"_id": {"$in": chunk}, "node_type": {"$in": list(RELATION_TYPES)}},
                {field: 1},
            ):
                blob = doc.get(field)
                if blob is None or getattr(blob, "subtype", None) != VECTOR_SUBTYPE:
                    continue
                self._sketch[(doc["_id"], field)] = unpack_vec(blob, self.m)

    def unit(self, rel_id: str, field: str) -> np.ndarray | None:
        if (rel_id, field) not in self._sketch:
            self.preload_sketches([rel_id], field)
        return self._sketch.get((rel_id, field))


def load_candidates(
    nodes: Any,
    *,
    shape_id: str,
    geometry_id: str | None,
    node_type: str = "chord",
    eligible_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    query: dict[str, Any] = {"node_type": node_type, "shape_id": shape_id}
    if geometry_id is not None:
        query["geometry_id"] = geometry_id
    if eligible_ids is not None:
        query["_id"] = {"$in": sorted(eligible_ids)}
    return list(nodes.find(query, REL_PROJECTION))


def count_candidates(
    nodes: Any,
    *,
    shape_id: str,
    geometry_id: str | None,
    node_type: str = "chord",
) -> int:
    query: dict[str, Any] = {"node_type": node_type, "shape_id": shape_id}
    if geometry_id is not None:
        query["geometry_id"] = geometry_id
    return int(nodes.count_documents(query))


VECTOR_V2_INDEX = "bary_vector_1024_v2"
SKETCH_V2_INDEX = "bary_sketch_4096_v2"
TENSION_SKETCH_V2_INDEX = "bary_tension_sketch_4096_v2"


def _mongo_ann(
    nodes: Any,
    index: str,
    path: str,
    vector: np.ndarray,
    k: int,
    extra_filter: dict[str, Any],
) -> list[str]:
    pipeline = [
        {
            "$vectorSearch": {
                "index": index,
                "path": path,
                "queryVector": [float(x) for x in vector],
                "numCandidates": max(k * 20, 200),
                "limit": int(k),
                "filter": extra_filter,
            }
        },
        {"$project": {"_id": 1}},
    ]
    return [str(doc["_id"]) for doc in nodes.aggregate(pipeline)]


def _role_exact_ids(nodes: Any, node_type: str, refs: Iterable[str]) -> set[str]:
    ids: set[str] = set()
    for role in ("cm1", "bridge", "cm2"):
        for doc in nodes.find(
            {"node_type": node_type, role: {"$in": [r for r in refs if r]}},
            {"_id": 1},
        ):
            ids.add(str(doc["_id"]))
    return ids


def hybrid_candidate_ids(
    config: Any,
    nodes: Any,
    reader: MongoRelationReader,
    qref: RelationRef,
    geometry_id: str,
    *,
    query_sketch: np.ndarray | None = None,
    query_tension_sketch: np.ndarray | None = None,
    tension_specified: bool = False,
    include_tension_channel: bool = True,
    ann_search: Any | None = None,
) -> dict[str, Any]:
    """Union of ANN and role-expansion candidates for the hybrid path (§7.2).

    Role expansion is performed per role through that role's index, and for a
    meta-chord each child is expanded through recursively scored/sketched
    neighbours in the corresponding parent role.
    """
    ann = ann_search or (
        lambda index, path, vector, k, filt: _mongo_ann(
            nodes, index, path, vector, k, filt
        )
    )
    node_type = qref.node_type
    sources: dict[str, int] = {}
    ids: set[str] = set()

    def _add(name: str, found: Iterable[str]) -> None:
        found = list(found)
        sources[name] = len(found)
        ids.update(found)

    if query_sketch is not None:
        _add(
            "sketch_ann",
            ann(
                SKETCH_V2_INDEX,
                "sketch",
                query_sketch,
                int(config.sketch_candidates),
                {
                    "node_type": node_type,
                    "shape_id": qref.shape_id,
                    "geometry_id": geometry_id,
                    "vector_status": "ready",
                },
            ),
        )
    if include_tension_channel and tension_specified and query_tension_sketch is not None:
        _add(
            "tension_ann",
            ann(
                TENSION_SKETCH_V2_INDEX,
                "sketch_tension",
                query_tension_sketch,
                int(config.tension_sketch_candidates),
                {
                    "node_type": node_type,
                    "shape_id": qref.shape_id,
                    "geometry_id": geometry_id,
                    "tension_vector_status": "ready",
                },
            ),
        )

    refs = (qref.cm1, qref.bridge, qref.cm2)
    _add("role_exact", _role_exact_ids(nodes, node_type, refs))

    if qref.is_meta:
        # Expand each query child through its own neighbours in the same role.
        expanded: set[str] = set()
        for role in ("cm1", "bridge", "cm2"):
            child = reader.get_node(getattr(qref, role))
            if child is None:
                continue
            child_sketch = reader.unit(child.id, "sketch") if child.id else None
            if child_sketch is None:
                continue
            neighbours = ann(
                SKETCH_V2_INDEX,
                "sketch",
                child_sketch,
                int(config.child_candidates_per_role),
                {
                    "node_type": child.node_type,
                    "shape_id": child.shape_id,
                    "geometry_id": geometry_id,
                    "vector_status": "ready",
                },
            )
            if not neighbours:
                continue
            for doc in nodes.find(
                {"node_type": node_type, role: {"$in": list(neighbours)}},
                {"_id": 1},
            ):
                expanded.add(str(doc["_id"]))
        sources["child_neighbour_expand"] = len(expanded)
        ids.update(expanded)
    else:
        # Expand per role through the corresponding chord role index.
        expanded = set()
        for role in ("cm1", "bridge", "cm2"):
            vector = reader.cm_map().get(getattr(qref, role))
            if vector is None:
                continue
            cm_ids = ann(
                VECTOR_V2_INDEX,
                "vector",
                vector,
                int(config.cm_candidates_per_role),
                {
                    "node_type": "cm",
                    "geometry_id": geometry_id,
                    "vector_status": "ready",
                },
            )
            if not cm_ids:
                continue
            for doc in nodes.find(
                {"node_type": node_type, role: {"$in": list(cm_ids)}}, {"_id": 1}
            ):
                expanded.add(str(doc["_id"]))
        sources["cm_neighbour_expand"] = len(expanded)
        ids.update(expanded)

    union_before_cap = len(ids)
    cap = int(config.candidate_id_cap)
    truncated = union_before_cap > cap
    ordered = sorted(ids)
    return {
        "ids": ordered[:cap],
        "sources": sources,
        "total": len(ordered[:cap]),
        "union_before_cap": union_before_cap,
        "truncated": truncated,
    }


def exact_rank_structural(
    reader: MongoRelationReader,
    query: RelationRef,
    candidate_docs: list[dict[str, Any]],
    *,
    score_mode: str,
    tension_mode: str,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
    pair_budget: int = 200_000,
) -> tuple[list[dict[str, Any]], int]:
    """Rank base chords with the recursive role-additive / bridge-only score."""
    if score_mode not in (ROLE_ADDITIVE, BRIDGE_ONLY):
        raise RelationSearchError(f"unsupported structural mode {score_mode!r}")
    refs = [_as_ref(doc) for doc in candidate_docs]
    # Preload every CM the scan will touch.
    cm_ids: set[str] = set()
    for ref in [query, *refs]:
        cm_ids.update((ref.cm1, ref.bridge, ref.cm2))
    reader.preload_cms(cm_ids)

    scorer = RelationScorer(
        reader, weights=weights, tension_mode=tension_mode, pair_budget=pair_budget
    )
    results, pairs = scorer.score_many(query, refs)
    ranked: list[dict[str, Any]] = []
    for ref, result in zip(refs, results):
        if not result.eligible:
            continue
        if score_mode == BRIDGE_ONLY:
            score = _bridge_only_score(
                reader, query, ref, tension_mode, scorer
            )
        else:
            score = result.score
        if score > 0.0:
            ranked.append(
                {
                    "id": ref.id,
                    "score": score,
                    "eligible": True,
                    "components": result.components,
                }
            )
    ranked.sort(key=lambda item: (-item["score"], str(item["id"])))
    return ranked, pairs


def _root_k(
    tension_mode: str,
    query: dict[str, str | None] | None,
    candidate: dict[str, str | None] | None,
) -> float:
    return evaluate_tension(tension_mode, query, candidate)[0]


def _exact_state_ok(
    query: RelationRef,
    candidate: RelationRef,
    reader: MongoRelationReader,
    depth: int = 0,
) -> bool:
    """Complete recursive tension equality for ``exact_state`` (plan §6.3)."""
    if depth > 64 or query.shape_id != candidate.shape_id or query.is_meta != candidate.is_meta:
        return False
    if query.tension is not None:
        cand = candidate.tension or {"cm1": None, "cm2": None}
        if (
            query.tension.get("cm1") != cand.get("cm1")
            or query.tension.get("cm2") != cand.get("cm2")
        ):
            return False
    if query.is_meta:
        for role in ("cm1", "bridge", "cm2"):
            child_q = reader.get_node(getattr(query, role))
            child_c = reader.get_node(getattr(candidate, role))
            if child_q is None or child_c is None:
                return False
            if not _exact_state_ok(child_q, child_c, reader, depth + 1):
                return False
    return True


def _bridge_only_score(
    reader: MongoRelationReader,
    query: RelationRef,
    candidate: RelationRef,
    tension_mode: str,
    scorer: RelationScorer,
) -> float:
    k = _root_k(tension_mode, query.tension, candidate.tension)
    if query.is_meta:
        # The bridge of a meta-chord is a child relation, scored recursively.
        child_q = reader.get_node(query.bridge)
        child_c = reader.get_node(candidate.bridge)
        if child_q is None or child_c is None:
            return 0.0
        child = scorer.score(child_q, child_c)
        return (k * child.score) if child.eligible else 0.0
    bridge = min(max(reader.cm_cosine(query.bridge, candidate.bridge), 0.0), 1.0)
    return k * bridge


def exact_rank_geometric(
    reader: MongoRelationReader,
    query: RelationRef,
    query_units: dict[str, np.ndarray],
    candidate_docs: list[dict[str, Any]],
    *,
    score_mode: str,
    tension_mode: str,
) -> tuple[list[dict[str, Any]], int]:
    """Rank base chords by a named geometric score.

    ``query_units`` holds the query chord's own ``sketch`` and, for the
    tension-aware channel, ``sketch_tension``.
    """
    refs = [_as_ref(doc) for doc in candidate_docs]
    pairs = 0
    if score_mode in (TENSOR_PRODUCT, TENSION_FACTOR_PRODUCT):
        cm_ids: set[str] = set()
        for ref in [query, *refs]:
            cm_ids.update((ref.cm1, ref.bridge, ref.cm2))
        reader.preload_cms(cm_ids)
    field = (
        "sketch_tension"
        if score_mode == TENSION_SKETCH_COSINE
        else "sketch"
    )
    reader.preload_sketches([r.id for r in refs if r.id], field)

    ranked: list[dict[str, Any]] = []
    for ref in refs:
        if tension_mode == EXACT_STATE and not _exact_state_ok(query, ref, reader):
            continue
        pairs += 1
        components: dict[str, Any] = {}
        if score_mode in (TENSOR_PRODUCT, TENSION_FACTOR_PRODUCT):
            c1 = reader.cm_cosine(query.cm1, ref.cm1)
            cb = reader.cm_cosine(query.bridge, ref.bridge)
            c2 = reader.cm_cosine(query.cm2, ref.cm2)
            score = factor_product(c1, cb, c2)
            components = {"factor_product": score, "c1": c1, "cb": cb, "c2": c2}
            if score_mode == TENSION_FACTOR_PRODUCT:
                k = _root_k(tension_mode, query.tension, ref.tension)
                score = score * k
                components["tension_k"] = k
        else:
            query_unit = query_units.get(field)
            candidate_unit = reader.unit(ref.id, field) if ref.id else None
            if query_unit is None or candidate_unit is None:
                continue
            score = float(np.dot(query_unit, candidate_unit))
            components = {"sketch_cosine": score}
        # Nonpositive scores are returned; the service filters them unless
        # include_nonpositive is requested (product/sketch baselines may be
        # negative or zero).
        ranked.append(
            {
                "id": ref.id,
                "score": score,
                "eligible": True,
                "components": components,
            }
        )
    ranked.sort(key=lambda item: (-item["score"], str(item["id"])))
    return ranked, pairs


# ---------------------------------------------------------------------------
# Lookup and bounded traversal
# ---------------------------------------------------------------------------


def _term_labels(nodes: Any, term_ids: Iterable[str]) -> dict[str, str]:
    ids = [str(t) for t in term_ids]
    if not ids:
        return {}
    labels: dict[str, str] = {}
    for doc in nodes.find(
        {"_id": {"$in": ids}, "node_type": "term"}, {"text": 1, "norm": 1}
    ):
        labels[str(doc["_id"])] = (
            doc.get("text") or doc.get("norm") or str(doc["_id"])
        )
    return labels


def _cm_view(nodes: Any, cm_id: str, cache: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if cm_id in cache:
        return cache[cm_id]
    doc = nodes.find_one({"_id": cm_id, "node_type": "cm"}, {"terms": 1})
    if doc is None:
        return None
    labels = _term_labels(nodes, doc.get("terms") or [])
    view = {
        "id": cm_id,
        "terms": [labels.get(str(t), str(t)) for t in doc.get("terms") or []],
    }
    cache[cm_id] = view
    return view


def get_relation_view(nodes: Any, relation_id: str, *, expand_depth: int = 0, _seen: set[str] | None = None) -> dict[str, Any] | None:
    doc = nodes.find_one(
        {"_id": relation_id, "node_type": {"$in": list(RELATION_TYPES)}},
        REL_PROJECTION,
    )
    if doc is None:
        return None
    seen = _seen if _seen is not None else set()
    if relation_id in seen or expand_depth < 0:
        return {"id": relation_id, "node_type": doc.get("node_type"), "cycle": True}
    seen = seen | {relation_id}
    cm_cache: dict[str, dict[str, Any]] = {}
    node_type = doc["node_type"]
    view: dict[str, Any] = {
        "id": doc["_id"],
        "node_type": node_type,
        "composition": doc.get("composition"),
        "depth": int(doc.get("depth", 0)),
        "level": int(doc.get("level", 0)),
        "shape_id": doc.get("shape_id"),
        "tension": doc.get("tension"),
        "tension_key": doc.get("tension_key"),
        "geometry_id": doc.get("geometry_id"),
        "vector_status": doc.get("vector_status"),
        "tension_vector_status": doc.get("tension_vector_status"),
        "n_attest": int(doc.get("n_attest", 0)),
        "theory_of_mind": sorted(doc.get("theory_of_mind") or []),
    }
    if node_type == "chord":
        view["cm1"] = _cm_view(nodes, doc["cm1"], cm_cache)
        view["bridge"] = _cm_view(nodes, doc["bridge"], cm_cache)
        view["cm2"] = _cm_view(nodes, doc["cm2"], cm_cache)
    else:
        view["cm1_id"] = doc["cm1"]
        view["bridge_id"] = doc["bridge"]
        view["cm2_id"] = doc["cm2"]
        if expand_depth > 0:
            view["cm1"] = get_relation_view(nodes, doc["cm1"], expand_depth=expand_depth - 1, _seen=seen)
            view["bridge"] = get_relation_view(nodes, doc["bridge"], expand_depth=expand_depth - 1, _seen=seen)
            view["cm2"] = get_relation_view(nodes, doc["cm2"], expand_depth=expand_depth - 1, _seen=seen)
    return view


def parents(
    nodes: Any, relation_id: str, *, role: str | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    roles = [role] if role in ("cm1", "bridge", "cm2") else ["cm1", "bridge", "cm2"]
    results: list[dict[str, Any]] = []
    for field in roles:
        for doc in nodes.find(
            {"node_type": "meta_chord", field: relation_id},
            REL_PROJECTION,
        ).limit(limit):
            results.append(
                {
                    "id": doc["_id"],
                    "role": field,
                    "depth": int(doc.get("depth", 0)),
                    "level": int(doc.get("level", 0)),
                    "tension": doc.get("tension"),
                }
            )
    results.sort(key=lambda item: (item["id"], item["role"]))
    return results[:limit]


def expand_relation(
    nodes: Any,
    relation_id: str,
    *,
    max_depth: int = 2,
    max_nodes: int = 200,
) -> dict[str, Any]:
    """BFS over the authoritative hierarchy references (§4.4).

    Retains every ordered reference and role occurrence, and reports both
    node-count and depth truncation explicitly.
    """
    objects: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    frontier: list[tuple[str, int, str]] = [(relation_id, 0, "root")]
    truncated = False
    depth_limited = False
    while frontier:
        current, depth, role = frontier.pop(0)
        if current in objects:
            # Repeated shared child: keep the additional role occurrence.
            objects[current]["roles"].append(role)
            continue
        if len(objects) >= max_nodes:
            truncated = True
            break
        doc = nodes.find_one(
            {"_id": current, "node_type": {"$in": list(RELATION_TYPES)}},
            REL_PROJECTION,
        )
        if doc is None:
            continue
        objects[current] = {
            "id": current,
            "node_type": doc["node_type"],
            "depth": int(doc.get("depth", 0)),
            "level": int(doc.get("level", 0)),
            "role": role,
            "roles": [role],
            "refs": {
                "cm1": doc.get("cm1"),
                "bridge": doc.get("bridge"),
                "cm2": doc.get("cm2"),
            },
            "tension": doc.get("tension"),
        }
        order.append(current)
        if doc["node_type"] == "meta_chord":
            if depth < max_depth:
                for child_role in ("cm1", "bridge", "cm2"):
                    frontier.append((doc[child_role], depth + 1, child_role))
            elif depth == max_depth:
                depth_limited = True
    return {
        "root": relation_id,
        "order": order,
        "objects_by_id": objects,
        "truncated": truncated,
        "depth_limited": depth_limited,
        "max_depth": max_depth,
        "max_nodes": max_nodes,
    }
"""Semantic context search over the ModelMemory flat graph.

Terms and CMs share the 1024-d centered embedding space.  A query is embedded
with the same Ollama model, L2-normalised, centered by the build's stored
``mu``, and normalised again.  Chords live in the 4096-d tensor-sketch space,
so text queries cannot be compared to a chord sketch directly; text chord
search is therefore mediated by the CM hits that share the query's 1024-d
space.  ``chord_search`` instead composes a chord sketch on the fly, exactly as
S4 does, and queries the 4096-d sketch index directly.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
from pymongo.collection import Collection

from mm.config import Config
from mm.db import connect
from mm.embed import Embedder, OllamaEmbedder
from mm.ids import base_shape_id, cm_id, normalize_term
from mm.meta_chords import (
    base_query_units,
    base_tension_sketcher,
    meta_channels,
    meta_shape_id,
    tension_key,
)
from mm.relations import (
    RelationSearchError,
    MongoRelationReader,
    RELATION_TYPES,
    count_candidates,
    exact_rank_geometric,
    exact_rank_structural,
    expand_relation as _expand_relation,
    get_relation_view,
    hybrid_candidate_ids,
    load_candidates,
    parents as _parents,
)
from mm.s3_cm import centroid
from mm.similarity import (
    BRIDGE_ONLY,
    COMPATIBLE,
    EXACT_STATE,
    GEOMETRIC_MODES,
    IGNORE,
    ROLE_ADDITIVE,
    TENSION_FACTOR_PRODUCT,
    TENSION_SKETCH_COSINE,
    SKETCH_COSINE,
    TENSOR_PRODUCT,
    SCORE_VERSION,
    RelationRef,
)
from mm.sketch import Sketch3
from mm.vectors import VECTOR_SUBTYPE, l2_normalise, unpack_vec
from mm.writer import ServingGate

BUILD_ID = "build"
VECTOR_INDEX = "bary_vector_1024"
SKETCH_INDEX = "bary_sketch_4096"
SKETCH_FIELD = "sketch"
DOC_TYPES = ("any", "term", "cm", "chord")
MAX_QUERY_LEN = 512
MAX_TOP_K = 20
MAX_CONTEXT = 20
MAX_CHORD_TERMS_PER_ROLE = 20
MAX_CHORD_TERMS_TOTAL = 60
MAX_SAMPLE = 10
CHORD_ROLES = ("cm1", "bridge", "cm2")


class ContextSearchError(RuntimeError):
    """Raised when the stored graph cannot serve a context search."""


def validate_search_request(
    query: str,
    doc_type: str = "any",
    top_k: int = 5,
    max_context: int = 3,
) -> tuple[str, str, int, int]:
    """Validate and clamp public context_search arguments."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    query = query.strip()
    if len(query) > MAX_QUERY_LEN:
        raise ValueError(
            f"query is too long ({len(query)} chars; max {MAX_QUERY_LEN})."
        )
    if doc_type not in DOC_TYPES:
        raise ValueError(
            "doc_type must be one of: " + ", ".join(DOC_TYPES) + "."
        )
    try:
        top_k = int(top_k)
        max_context = int(max_context)
    except (TypeError, ValueError) as exc:
        raise ValueError("top_k and max_context must be integers.") from exc
    top_k = min(max(top_k, 1), MAX_TOP_K)
    max_context = min(max(max_context, 1), MAX_CONTEXT)
    return query, doc_type, top_k, max_context


def validate_random_request(
    n: int = 1,
    neighbours_k: int = 3,
    min_attest: int = 1,
) -> tuple[int, int, int]:
    """Validate and clamp random_chord sampling arguments."""
    try:
        n = int(n)
        neighbours_k = int(neighbours_k)
        min_attest = int(min_attest)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "n, neighbours_k and min_attest must be integers."
        ) from exc
    n = min(max(n, 1), MAX_SAMPLE)
    neighbours_k = min(max(neighbours_k, 1), MAX_SAMPLE)
    min_attest = max(min_attest, 0)
    return n, neighbours_k, min_attest


def _normalise_chord_role(name: str, terms: Any) -> list[str]:
    if isinstance(terms, str):
        terms = [terms]
    if not isinstance(terms, (list, tuple)):
        raise ValueError(f"{name} must be a string or a list of strings.")
    normalised: list[str] = []
    for term in terms:
        if not isinstance(term, str):
            raise ValueError(f"{name} must contain only strings.")
        norm = normalize_term(term)
        if not norm:
            raise ValueError(
                f"{name} contains a term that normalises to empty."
            )
        normalised.append(norm)
    # S1 sorts and dedupes each role before the CM id is derived.
    role = sorted(set(normalised))
    if not role:
        raise ValueError(f"{name} must contain at least one term.")
    if len(role) > MAX_CHORD_TERMS_PER_ROLE:
        raise ValueError(
            f"{name} has {len(role)} unique terms; "
            f"max {MAX_CHORD_TERMS_PER_ROLE}."
        )
    return role


def validate_chord_request(
    cm1_terms: Any,
    bridge_terms: Any,
    cm2_terms: Any,
    top_k: int = 5,
) -> tuple[list[str], list[str], list[str], int]:
    """Validate and normalise the three term lists of a chord query."""
    roles = (
        _normalise_chord_role("cm1_terms", cm1_terms),
        _normalise_chord_role("bridge_terms", bridge_terms),
        _normalise_chord_role("cm2_terms", cm2_terms),
    )
    unique = {term for role in roles for term in role}
    if len(unique) > MAX_CHORD_TERMS_TOTAL:
        raise ValueError(
            f"chord uses {len(unique)} unique terms; "
            f"max {MAX_CHORD_TERMS_TOTAL}."
        )
    try:
        top_k = int(top_k)
    except (TypeError, ValueError) as exc:
        raise ValueError("top_k must be an integer.") from exc
    top_k = min(max(top_k, 1), MAX_TOP_K)
    return roles[0], roles[1], roles[2], top_k


def compose_chord_sketch(
    cm1: Sequence[float] | np.ndarray,
    bridge: Sequence[float] | np.ndarray,
    cm2: Sequence[float] | np.ndarray,
    *,
    dim: int,
    m: int,
    seeds: Sequence[int],
) -> np.ndarray:
    """Compose and normalise a chord sketch exactly as S4 does.

    The three inputs are the centered CM vectors; S4 passes them through
    ``Sketch3(dim, m, seeds)`` and L2-normalises the result before storing it
    in the ``sketch`` field.
    """
    arrays = [
        np.asarray(vector, dtype=np.float32) for vector in (cm1, bridge, cm2)
    ]
    for index, vector in enumerate(arrays):
        if vector.shape != (int(dim),):
            raise ValueError(
                f"CM vector {index} has shape {vector.shape}, "
                f"expected ({int(dim)},)."
            )
        if not np.isfinite(vector).all():
            raise ValueError(f"CM vector {index} contains non-finite values.")
    sketch = Sketch3(int(dim), int(m), [int(seed) for seed in seeds])(*arrays)
    return l2_normalise(sketch)


def center_query(
    raw: Sequence[float] | np.ndarray,
    mu: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Apply the build's centering transform to one raw query vector.

    ``raw`` is the unit-normalised Ollama output.  Stored term/CM vectors are
    ``normalize(raw - mu)``, so the same transform must be used for queries.
    """
    raw_array = np.asarray(raw, dtype=np.float32)
    mu_array = np.asarray(mu, dtype=np.float32)
    if raw_array.shape != mu_array.shape:
        raise ValueError(
            f"query vector shape {raw_array.shape} does not match "
            f"mu shape {mu_array.shape}"
        )
    if not np.isfinite(raw_array).all() or not np.isfinite(mu_array).all():
        raise ValueError("query vector and mu must be finite")
    return l2_normalise(l2_normalise(raw_array) - mu_array)


def rank_chord_candidates(
    chords: Iterable[dict[str, Any]],
    cm_scores: dict[str, float],
) -> list[dict[str, Any]]:
    """Rank chords by their best-matching role CM.

    A text query reaches chord space through CM hits.  A chord is relevant if
    any of its cm1/bridge/cm2 roles is a strong CM hit; the strongest role is
    used as the chord score, while all matching roles are reported.
    """
    ranked: list[dict[str, Any]] = []
    for chord in chords:
        matched: dict[str, dict[str, Any]] = {}
        for role in CHORD_ROLES:
            cm_id = chord.get(role)
            if cm_id in cm_scores:
                matched[role] = {
                    "id": str(cm_id),
                    "score": round(float(cm_scores[cm_id]), 4),
                }
        if not matched:
            continue
        score = max(item["score"] for item in matched.values())
        ranked.append(
            {
                "score": round(float(score), 4),
                "chord": chord,
                "matched_cms": matched,
            }
        )
    ranked.sort(key=lambda item: (-item["score"], str(item["chord"].get("_id"))))
    return ranked


def attestation_view(doc: dict[str, Any]) -> dict[str, Any]:
    """Trim an attestation to the payload useful in a search response."""
    return {
        "id": str(doc.get("_id")),
        "source_line": doc.get("source_line"),
        "source_mb_id": doc.get("source_mb_id"),
        "source_level": doc.get("source_level"),
        "tension_status": doc.get("tension_status"),
        "author": doc.get("author"),
        "rationale": doc.get("rationale"),
        "grounding_probes": list(doc.get("grounding_probes") or []),
        "theory_of_mind": doc.get("theory_of_mind"),
        "independence": doc.get("independence"),
    }


class ContextSearchService:
    """Read-only semantic search service for one ModelMemory build."""

    def __init__(
        self,
        config: Config,
        *,
        client: Any | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.config = config
        self.dim = int(config.embedding["d"])
        self.sketch_m = int(config.sketch["m"])
        self.sketch_seeds = [int(seed) for seed in config.sketch["seeds"]]
        self._owns_client = client is None
        self.client = client or connect(
            config.mongo.uri, timeout_ms=120_000, max_pool_size=10
        )
        db = self.client[config.mongo.database]
        self.nodes: Collection = db[config.mongo.nodes]
        self.attestations: Collection = db[config.mongo.attestations]
        self.meta: Collection = db[config.mongo.meta]
        self._embedder = embedder
        self._mu: np.ndarray | None = None
        self._mu_key: tuple[Any, Any] | None = None
        self._gate = ServingGate(config, meta=self.meta)

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def _embedder_instance(self) -> Embedder:
        if self._embedder is None:
            io = self.config.embedding_io
            self._embedder = OllamaEmbedder(
                url=str(io["url"]),
                model=str(self.config.embedding["model"]),
                dim=self.dim,
                batch_size=int(io["batch_size"]),
                num_thread=int(io["num_thread"]),
                num_gpu=int(io["num_gpu"]),
                timeout_seconds=float(io["timeout_seconds"]),
                retries=int(io["retries"]),
                keep_alive=str(io["keep_alive"]),
            )
        return self._embedder

    def _load_mu(self) -> np.ndarray:
        doc = self.meta.find_one(
            {"_id": BUILD_ID}, {"embedding": 1, "generation": 1}
        )
        if doc is None:
            raise ContextSearchError(
                "bary_meta build document is missing; run mm.update and "
                "mm.s5_indexes first."
            )
        embedding = doc.get("embedding") or {}
        blob = embedding.get("mu")
        if blob is None:
            raise ContextSearchError(
                "bary_meta.embedding.mu is missing; rerun S2 to write the "
                "centering vector."
            )
        key = (doc.get("generation"), embedding.get("mu_sha"))
        if self._mu is not None and key == self._mu_key:
            return self._mu
        mu = unpack_vec(blob, self.dim)
        if mu.shape != (self.dim,):
            raise ContextSearchError(
                f"stored mu has shape {mu.shape}, expected ({self.dim},)."
            )
        if not np.isfinite(mu).all():
            raise ContextSearchError("stored mu contains non-finite values.")
        self._mu = mu
        self._mu_key = key
        return mu

    def embed_query(self, query: str) -> list[float]:
        raw = self._embedder_instance().embed([query])[0]
        return center_query(raw, self._load_mu()).tolist()

    def search(
        self,
        query: str,
        doc_type: str = "any",
        top_k: int = 5,
        max_context: int = 3,
        include_attestations: bool = True,
    ) -> list[dict[str, Any]]:
        query, doc_type, top_k, max_context = validate_search_request(
            query, doc_type, top_k, max_context
        )
        with self._gate.request():
            query_vector = self.embed_query(query)
            if doc_type == "chord":
                return self._search_chords(
                    query_vector, top_k, include_attestations
                )
            hits = self._vector_hits(
                query_vector,
                node_type=None if doc_type == "any" else doc_type,
                limit=top_k,
            )
            return self._expand_hits(
                hits, max_context=max_context,
                include_attestations=include_attestations,
            )

    def embed_terms(self, terms: Iterable[str]) -> dict[str, np.ndarray]:
        """Embed and center terms exactly as S2 stores them on term nodes."""
        unique = sorted(set(terms))
        if not unique:
            return {}
        raw = self._embedder_instance().embed(unique)
        if len(raw) != len(unique):
            raise ContextSearchError(
                f"embedder returned {len(raw)} vectors for "
                f"{len(unique)} terms."
            )
        mu = self._load_mu()
        return {
            term: center_query(vector, mu)
            for term, vector in zip(unique, raw, strict=True)
        }

    def compose_chord_vector(
        self,
        cm1_terms: Sequence[str],
        bridge_terms: Sequence[str],
        cm2_terms: Sequence[str],
    ) -> np.ndarray:
        """Build the 4096-d sketch for a chord from its three role term lists.

        Mirrors the S4 path: embed and center each term (S2), take the
        L2-normalised mean of each role's term vectors (S3 centroid), then
        apply ``Sketch3`` and normalise (S4).
        """
        term_vectors = self.embed_terms(
            [*cm1_terms, *bridge_terms, *cm2_terms]
        )
        vectors = [
            centroid([term_vectors[term] for term in role])
            for role in (cm1_terms, bridge_terms, cm2_terms)
        ]
        return compose_chord_sketch(
            vectors[0],
            vectors[1],
            vectors[2],
            dim=self.dim,
            m=self.sketch_m,
            seeds=self.sketch_seeds,
        )

    def search_chord(
        self,
        cm1_terms: Any,
        bridge_terms: Any,
        cm2_terms: Any,
        top_k: int = 5,
        include_attestations: bool = True,
    ) -> list[dict[str, Any]]:
        """Search chords by composing the query chord's sketch on the fly."""
        cm1_terms, bridge_terms, cm2_terms, top_k = validate_chord_request(
            cm1_terms, bridge_terms, cm2_terms, top_k
        )
        with self._gate.request():
            sketch = self.compose_chord_vector(
                cm1_terms, bridge_terms, cm2_terms
            )
            hits = self._sketch_hits(sketch.tolist(), limit=top_k)
            if not hits:
                return []
            cm_views: dict[str, dict[str, Any]] = {}
            views = self._chord_views(hits, cm_views, include_attestations)
            results: list[dict[str, Any]] = []
            for hit in hits:
                chord_id = str(hit["_id"])
                view = views.get(chord_id)
                if view is None:
                    continue
                view["score"] = round(float(hit.get("score", 0.0)), 4)
                results.append(view)
            return results

    def _sketch_hits(
        self,
        query_vector: list[float],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        return list(
            self.nodes.aggregate(
                [
                    {
                        "$vectorSearch": {
                            "index": SKETCH_INDEX,
                            "path": SKETCH_FIELD,
                            "queryVector": query_vector,
                            "numCandidates": max(limit * 10, 200),
                            "limit": limit,
                            "filter": {"node_type": "chord"},
                        }
                    },
                    {"$addFields": {"score": {"$meta": "vectorSearchScore"}}},
                ]
            )
        )

    def random_chord(
        self,
        n: int = 1,
        include_attestations: bool = True,
        min_attest: int = 1,
        theory_of_mind: str | None = None,
        with_neighbours: bool = False,
        neighbours_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Sample one or more random chord seeds from the graph.

        The seed analog of BaryGraph's ``sample_metabary``: pick random L13
        chords (optionally only ones attested by a given entity) and return
        their role term lists, tension, and attestations.  With
        ``with_neighbours`` the chord's own stored sketch is used to fetch its
        nearest chords, so a seed arrives with its local neighbourhood.
        """
        n, neighbours_k, min_attest = validate_random_request(
            n, neighbours_k, min_attest
        )
        with self._gate.request():
            match: dict[str, Any] = {
                "node_type": "chord",
                "n_attest": {"$gte": min_attest},
            }
            if theory_of_mind:
                match["theory_of_mind"] = theory_of_mind
            docs = list(
                self.nodes.aggregate(
                    [{"$match": match}, {"$sample": {"size": n}}]
                )
            )
            if not docs:
                return []
            cm_views: dict[str, dict[str, Any]] = {}
            views = self._chord_views(docs, cm_views, include_attestations)
            results: list[dict[str, Any]] = []
            for doc in docs:
                chord_id = str(doc["_id"])
                view = views.get(chord_id)
                if view is None:
                    continue
                if with_neighbours:
                    view["neighbours"] = self._sketch_neighbours(
                        doc, neighbours_k, include_attestations
                    )
                results.append(view)
            return results

    def _sketch_neighbours(
        self,
        chord: dict[str, Any],
        k: int,
        include_attestations: bool,
    ) -> list[dict[str, Any]]:
        blob = chord.get(SKETCH_FIELD)
        if blob is None or getattr(blob, "subtype", None) != VECTOR_SUBTYPE:
            return []
        vector = unpack_vec(blob, self.sketch_m).tolist()
        hits = list(
            self.nodes.aggregate(
                [
                    {
                        "$vectorSearch": {
                            "index": SKETCH_INDEX,
                            "path": SKETCH_FIELD,
                            "queryVector": vector,
                            "numCandidates": max(k * 10, 100),
                            "limit": k + 1,
                            "filter": {"node_type": "chord"},
                        }
                    },
                    {"$addFields": {"score": {"$meta": "vectorSearchScore"}}},
                ]
            )
        )
        chord_id = str(chord["_id"])
        hits = [hit for hit in hits if str(hit["_id"]) != chord_id][:k]
        if not hits:
            return []
        cm_views: dict[str, dict[str, Any]] = {}
        views = self._chord_views(hits, cm_views, include_attestations)
        out: list[dict[str, Any]] = []
        for hit in hits:
            view = views.get(str(hit["_id"]))
            if view is None:
                continue
            view["score"] = round(float(hit.get("score", 0.0)), 4)
            out.append(view)
        return out

    def _vector_hits(
        self,
        query_vector: list[float],
        *,
        node_type: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        stage: dict[str, Any] = {
            "index": VECTOR_INDEX,
            "path": "vector",
            "queryVector": query_vector,
            "numCandidates": max(limit * 10, 200),
            "limit": limit,
        }
        if node_type:
            stage["filter"] = {"node_type": node_type}
        return list(
            self.nodes.aggregate(
                [
                    {"$vectorSearch": stage},
                    {"$addFields": {"score": {"$meta": "vectorSearchScore"}}},
                ]
            )
        )

    def _term_labels(self, term_ids: Iterable[str]) -> dict[str, str]:
        ids = [str(term_id) for term_id in term_ids]
        if not ids:
            return {}
        labels: dict[str, str] = {}
        for doc in self.nodes.find(
            {"_id": {"$in": ids}, "node_type": "term"},
            {"text": 1, "norm": 1},
        ):
            labels[str(doc["_id"])] = (
                doc.get("text") or doc.get("norm") or str(doc["_id"])
            )
        return labels

    def _load_cm_views(
        self, cm_ids: Iterable[str], cache: dict[str, dict[str, Any]]
    ) -> None:
        missing = [str(cm_id) for cm_id in cm_ids if str(cm_id) not in cache]
        if not missing:
            return
        docs = list(
            self.nodes.find(
                {"_id": {"$in": missing}, "node_type": "cm"},
                {"terms": 1},
            )
        )
        term_ids: set[str] = set()
        for doc in docs:
            term_ids.update(str(term_id) for term_id in doc.get("terms") or [])
        labels = self._term_labels(term_ids)
        for doc in docs:
            cm_id = str(doc["_id"])
            cache[cm_id] = {
                "id": cm_id,
                "terms": [
                    labels.get(str(term_id), str(term_id))
                    for term_id in doc.get("terms") or []
                ],
            }

    def _chords_for_cm_ids(
        self, cm_ids: Iterable[str], *, limit: int
    ) -> list[dict[str, Any]]:
        ids = [str(cm_id) for cm_id in cm_ids]
        if not ids:
            return []
        query = {
            "node_type": "chord",
            "$or": [
                {"cm1": {"$in": ids}},
                {"bridge": {"$in": ids}},
                {"cm2": {"$in": ids}},
            ],
        }
        projection = {
            "_id": 1,
            "node_type": 1,
            "level": 1,
            "cm1": 1,
            "bridge": 1,
            "cm2": 1,
            "tension": 1,
            "theory_of_mind": 1,
            "n_attest": 1,
        }
        return list(self.nodes.find(query, projection).limit(limit))

    def _chord_views(
        self,
        chords: Iterable[dict[str, Any]],
        cm_views: dict[str, dict[str, Any]],
        include_attestations: bool,
    ) -> dict[str, dict[str, Any]]:
        chord_list = list(chords)
        if not chord_list:
            return {}
        all_cm_ids: set[str] = set()
        for chord in chord_list:
            for role in CHORD_ROLES:
                if chord.get(role):
                    all_cm_ids.add(str(chord[role]))
        self._load_cm_views(all_cm_ids, cm_views)

        attestations_by_chord: dict[str, list[dict[str, Any]]] = {}
        if include_attestations:
            chord_ids = [str(chord["_id"]) for chord in chord_list]
            for doc in self.attestations.find(
                {
                    "$or": [
                        {"chord": {"$in": chord_ids}},
                        {"object_id": {"$in": chord_ids}},
                    ]
                },
                {
                    "_id": 1,
                    "chord": 1,
                    "object_id": 1,
                    "source_line": 1,
                    "source_mb_id": 1,
                    "source_level": 1,
                    "tension_status": 1,
                    "author": 1,
                    "rationale": 1,
                    "grounding_probes": 1,
                    "theory_of_mind": 1,
                    "independence": 1,
                },
            ).sort("source_line", 1):
                chord_id = str(doc.get("chord") or doc.get("object_id"))
                attestations_by_chord.setdefault(chord_id, []).append(
                    attestation_view(doc)
                )

        views: dict[str, dict[str, Any]] = {}
        for chord in chord_list:
            chord_id = str(chord["_id"])
            node_type = chord.get("node_type", "chord")
            if node_type == "meta_chord":
                roles = {
                    role: {"id": chord.get(role)} for role in CHORD_ROLES
                }
            else:
                roles = {
                    role: cm_views.get(str(chord.get(role)))
                    for role in CHORD_ROLES
                }
            view = {
                "id": chord_id,
                "node_type": node_type,
                "level": chord.get("level", 13),
                "depth": chord.get("depth"),
                "shape_id": chord.get("shape_id"),
                "tension_key": chord.get("tension_key"),
                "cm1": roles["cm1"],
                "bridge": roles["bridge"],
                "cm2": roles["cm2"],
                "tension": chord.get("tension"),
                "theory_of_mind": list(chord.get("theory_of_mind") or []),
                "n_attest": chord.get("n_attest", 0),
            }
            if include_attestations:
                view["attestations"] = attestations_by_chord.get(chord_id, [])
            views[chord_id] = view
        return views

    def _expand_hits(
        self,
        hits: list[dict[str, Any]],
        *,
        max_context: int,
        include_attestations: bool,
    ) -> list[dict[str, Any]]:
        if not hits:
            return []

        cm_ids_by_hit: dict[str, list[str]] = {}
        all_cm_ids: set[str] = set()
        for hit in hits:
            hit_id = str(hit["_id"])
            node_type = hit.get("node_type")
            if node_type == "term":
                cm_ids = [
                    str(doc["_id"])
                    for doc in self.nodes.find(
                        {"node_type": "cm", "terms": hit["_id"]},
                        {"_id": 1},
                    ).limit(max_context)
                ]
                cm_ids_by_hit[hit_id] = cm_ids
                all_cm_ids.update(cm_ids)
            elif node_type == "cm":
                cm_ids_by_hit[hit_id] = [hit_id]
                all_cm_ids.add(hit_id)

        cm_views: dict[str, dict[str, Any]] = {}
        if all_cm_ids:
            self._load_cm_views(all_cm_ids, cm_views)

        chords = self._chords_for_cm_ids(
            all_cm_ids, limit=max(len(all_cm_ids) * 8, 50)
        )
        chords_by_cm: dict[str, list[dict[str, Any]]] = {
            cm_id: [] for cm_id in all_cm_ids
        }
        for chord in chords:
            chord_id = str(chord.get("_id"))
            for role in CHORD_ROLES:
                cm_id = str(chord.get(role))
                bucket = chords_by_cm.get(cm_id)
                if bucket is None or len(bucket) >= max_context:
                    continue
                if any(str(existing.get("_id")) == chord_id for existing in bucket):
                    continue
                bucket.append(chord)

        selected_by_hit: dict[str, list[dict[str, Any]]] = {}
        selected_by_id: dict[str, dict[str, Any]] = {}
        for hit in hits:
            hit_id = str(hit["_id"])
            selected: list[dict[str, Any]] = []
            for cm_id in cm_ids_by_hit.get(hit_id, []):
                for chord in chords_by_cm.get(cm_id, []):
                    if len(selected) >= max_context:
                        break
                    chord_id = str(chord.get("_id"))
                    if any(
                        str(existing.get("_id")) == chord_id
                        for existing in selected
                    ):
                        continue
                    selected.append(chord)
                    selected_by_id[chord_id] = chord
                if len(selected) >= max_context:
                    break
            selected_by_hit[hit_id] = selected

        chord_views = self._chord_views(
            selected_by_id.values(), cm_views, include_attestations
        )

        results: list[dict[str, Any]] = []
        for hit in hits:
            hit_id = str(hit["_id"])
            node_type = hit.get("node_type")
            result: dict[str, Any] = {
                "id": hit_id,
                "score": round(float(hit.get("score", 0.0)), 4),
                "node_type": node_type,
                "level": hit.get("level"),
            }
            if node_type == "term":
                result["text"] = hit.get("text")
                result["norm"] = hit.get("norm")
                result["cms"] = [
                    {"id": cm_id, "terms": cm_views[cm_id]["terms"]}
                    for cm_id in cm_ids_by_hit.get(hit_id, [])
                    if cm_id in cm_views
                ]
            elif node_type == "cm":
                cm_view = cm_views.get(hit_id)
                result["terms"] = cm_view["terms"] if cm_view else []
            else:
                for field in ("text", "terms", "cm1", "bridge", "cm2",
                              "tension", "n_attest"):
                    if field in hit:
                        result[field] = hit[field]
            result["chords"] = [
                chord_views[str(chord["_id"])]
                for chord in selected_by_hit.get(hit_id, [])
                if str(chord["_id"]) in chord_views
            ]
            results.append(result)
        return results

    def _search_chords(
        self,
        query_vector: list[float],
        top_k: int,
        include_attestations: bool,
    ) -> list[dict[str, Any]]:
        cm_hits = self._vector_hits(
            query_vector, node_type="cm", limit=max(top_k * 10, 50)
        )
        if not cm_hits:
            return []
        cm_scores = {
            str(hit["_id"]): float(hit.get("score", 0.0)) for hit in cm_hits
        }
        chords = self._chords_for_cm_ids(
            cm_scores, limit=max(len(cm_scores) * 8, 100)
        )
        ranked = rank_chord_candidates(chords, cm_scores)[:top_k]
        if not ranked:
            return []

        cm_views: dict[str, dict[str, Any]] = {}
        chord_views = self._chord_views(
            [item["chord"] for item in ranked],
            cm_views,
            include_attestations,
        )
        results: list[dict[str, Any]] = []
        for item in ranked:
            chord_id = str(item["chord"]["_id"])
            view = chord_views[chord_id]
            view["score"] = item["score"]
            view["matched_cms"] = item["matched_cms"]
            results.append(view)
        return results

    # --- v2 relation search (plan §6, §7) -----------------------------------

    def _reader(self) -> MongoRelationReader:
        return MongoRelationReader(self.nodes, dim=self.dim, m=self.sketch_m)

    def _load_geometry_id(self) -> str | None:
        doc = self.meta.find_one({"_id": BUILD_ID}, {"geometry_id": 1})
        return (doc or {}).get("geometry_id")

    def _ann_ready(self) -> bool:
        doc = self.meta.find_one({"_id": BUILD_ID}, {"ann_ready": 1})
        return bool((doc or {}).get("ann_ready", False))

    def _resolve_tension_mode(
        self,
        score_mode: str,
        requested: str,
        query_tension: dict[str, Any] | None,
        *,
        is_meta: bool = False,
    ) -> str:
        if requested and requested != "auto":
            mode = requested
        elif score_mode in (TENSOR_PRODUCT, SKETCH_COSINE):
            mode = IGNORE
        elif score_mode in (TENSION_FACTOR_PRODUCT, TENSION_SKETCH_COSINE):
            mode = COMPATIBLE
        elif is_meta:
            # Omitted tension on a meta query keeps compatible semantics with a
            # root presence mask (root K=1); descendant tensions participate.
            mode = COMPATIBLE
        elif query_tension is None:
            mode = IGNORE
        else:
            mode = COMPATIBLE
        if score_mode in (TENSOR_PRODUCT, SKETCH_COSINE) and mode == COMPATIBLE:
            raise RelationSearchError(
                "compatible is undefined for the compressed geometric baselines; "
                "use ignore or exact_state"
            )
        if score_mode in (TENSION_FACTOR_PRODUCT, TENSION_SKETCH_COSINE):
            if mode == IGNORE:
                raise RelationSearchError(
                    "tension-aware geometric modes reject ignore"
                )
            if query_tension is None:
                raise RelationSearchError(
                    "tension-aware geometric modes require a query tension"
                )
        return mode

    def _attestations_for(self, relation_id: str) -> list[dict[str, Any]]:
        docs = self.attestations.find(
            {"$or": [{"chord": relation_id}, {"object_id": relation_id}]}
        ).sort("source_line", 1)
        return [attestation_view(doc) for doc in docs]

    def search_relations(
        self,
        *,
        relation_id: str | None = None,
        cm1_terms: Any = None,
        bridge_terms: Any = None,
        cm2_terms: Any = None,
        tension: dict[str, Any] | None = None,
        score_mode: str = ROLE_ADDITIVE,
        tension_mode: str = "auto",
        execution: str = "auto",
        top_k: int = 10,
        include_attestations: bool = False,
        include_nonpositive: bool = False,
    ) -> dict[str, Any]:
        """Exact named-score search over base chords (plan §6-§7)."""
        if score_mode not in (ROLE_ADDITIVE, BRIDGE_ONLY, *GEOMETRIC_MODES):
            raise RelationSearchError(f"unknown score_mode {score_mode!r}")
        if execution not in ("auto", "exact", "hybrid"):
            raise RelationSearchError(f"unknown execution {execution!r}")
        with self._gate.request():
            geometry_id = self._load_geometry_id()
            if geometry_id is None:
                raise RelationSearchError(
                    "graph is not migrated to mm-v2; run mm.migrate_v2 first"
                )
            reader = self._reader()
            query_units: dict[str, np.ndarray] = {}
            if relation_id is not None:
                if any(x is not None for x in (cm1_terms, bridge_terms, cm2_terms)):
                    raise ValueError(
                        "provide either relation_id or role term lists, not both"
                    )
                qref = reader.get_node(relation_id)
                if qref is None:
                    raise RelationSearchError(f"relation {relation_id} not found")
                for field in ("sketch", "sketch_tension"):
                    doc = self.nodes.find_one(
                        {"_id": relation_id}, {field: 1}
                    ) or {}
                    blob = doc.get(field)
                    if blob is not None and getattr(
                        blob, "subtype", None
                    ) == VECTOR_SUBTYPE:
                        query_units[field] = unpack_vec(blob, self.sketch_m)
                if not qref.is_meta:
                    reader.preload_cms([qref.cm1, qref.bridge, qref.cm2])
            else:
                if cm1_terms is None or bridge_terms is None or cm2_terms is None:
                    raise ValueError(
                        "provide relation_id or all three role term lists"
                    )
                c1, b, c2, top_k = validate_chord_request(
                    cm1_terms, bridge_terms, cm2_terms, top_k
                )
                term_vectors = self.embed_terms([*c1, *b, *c2])
                vecs = [
                    centroid([term_vectors[t] for t in role])
                    for role in (c1, b, c2)
                ]
                ids = [cm_id(c1), cm_id(b), cm_id(c2)]
                qref = RelationRef(
                    node_type="chord",
                    cm1=ids[0],
                    bridge=ids[1],
                    cm2=ids[2],
                    shape_id=base_shape_id(),
                    depth=0,
                    tension=tension,
                    id=None,
                )
                for cid, vector in zip(ids, vecs):
                    reader.register_virtual_cm(cid, vector)
                query_units = base_query_units(
                    self.config,
                    vecs[0],
                    vecs[1],
                    vecs[2],
                    tension or {"cm1": None, "cm2": None},
                )
            return self._run_relation_search(
                reader,
                qref,
                query_units,
                geometry_id=geometry_id,
                score_mode=score_mode,
                tension_mode=tension_mode,
                execution=execution,
                top_k=top_k,
                include_attestations=include_attestations,
                include_nonpositive=include_nonpositive,
            )

    def search_meta_chords(
        self,
        cm1_id: str,
        bridge_id: str,
        cm2_id: str,
        *,
        tension: dict[str, Any] | None = None,
        score_mode: str = ROLE_ADDITIVE,
        tension_mode: str = "auto",
        execution: str = "auto",
        top_k: int = 10,
        include_attestations: bool = False,
        include_nonpositive: bool = False,
    ) -> dict[str, Any]:
        """Score meta-chords structurally similar to a three-child query."""
        with self._gate.request():
            geometry_id = self._load_geometry_id()
            if geometry_id is None:
                raise RelationSearchError(
                    "graph is not migrated to mm-v2; run mm.migrate_v2 first"
                )
            reader = self._reader()
            children = [
                reader.get_node(child)
                for child in (cm1_id, bridge_id, cm2_id)
            ]
            if any(child is None for child in children):
                raise RelationSearchError("a query child relation was not found")
            qref = RelationRef(
                node_type="meta_chord",
                cm1=cm1_id,
                bridge=bridge_id,
                cm2=cm2_id,
                shape_id=meta_shape_id([child.shape_id for child in children]),
                depth=1 + max(child.depth for child in children),
                tension=tension,
                id=None,
            )
            query_units: dict[str, np.ndarray] = {}
            fields = meta_channels(
                self.config,
                [reader.unit(child.id, "sketch") for child in children],
                [reader.unit(child.id, "sketch_tension") for child in children],
                tension or {"cm1": None, "cm2": None},
            )
            for field in ("sketch", "sketch_tension"):
                if field in fields:
                    query_units[field] = unpack_vec(fields[field], self.sketch_m)
            return self._run_relation_search(
                reader,
                qref,
                query_units,
                geometry_id=geometry_id,
                score_mode=score_mode,
                tension_mode=tension_mode,
                execution=execution,
                top_k=top_k,
                include_attestations=include_attestations,
                include_nonpositive=include_nonpositive,
            )

    def _run_relation_search(
        self,
        reader: MongoRelationReader,
        qref: RelationRef,
        query_units: dict[str, np.ndarray],
        *,
        geometry_id: str,
        score_mode: str,
        tension_mode: str,
        execution: str,
        top_k: int,
        include_attestations: bool,
        include_nonpositive: bool,
    ) -> dict[str, Any]:
        if score_mode in (TENSOR_PRODUCT, TENSION_FACTOR_PRODUCT) and qref.is_meta:
            raise RelationSearchError(
                "meta factor-product scoring is not supported; use role_additive, "
                "bridge_only, or sketch_cosine"
            )
        mode = self._resolve_tension_mode(
            score_mode, tension_mode, qref.tension, is_meta=qref.is_meta
        )
        node_type = qref.node_type
        eligible = count_candidates(
            self.nodes,
            shape_id=qref.shape_id,
            geometry_id=geometry_id,
            node_type=node_type,
        )
        use_exact = execution == "exact" or (
            execution == "auto"
            and eligible <= self.config.exact_scan_threshold
        )
        if execution == "exact" and eligible > self.config.exact_scan_threshold:
            raise RelationSearchError(
                f"exact requested but eligible population {eligible} exceeds "
                f"threshold {self.config.exact_scan_threshold}"
            )
        candidate_report: dict[str, Any] | None = None
        if use_exact:
            docs = load_candidates(
                self.nodes,
                shape_id=qref.shape_id,
                geometry_id=geometry_id,
                node_type=node_type,
            )
            resolved_execution = "exact"
        else:
            if not self._ann_ready():
                raise RelationSearchError(
                    "hybrid_unavailable: v2 ANN indexes are not validated "
                    "(ann_ready is false); install indexes via S5 or use exact"
                )
            candidates = hybrid_candidate_ids(
                self.config,
                self.nodes,
                reader,
                qref,
                geometry_id,
                query_sketch=query_units.get("sketch"),
                query_tension_sketch=query_units.get("sketch_tension"),
                tension_specified=qref.tension is not None,
                include_tension_channel=mode != IGNORE,
            )
            if candidates["truncated"]:
                raise RelationSearchError(
                    f"candidate union {candidates['union_before_cap']} exceeds cap "
                    f"{self.config.candidate_id_cap}; exact serving required"
                )
            docs = load_candidates(
                self.nodes,
                shape_id=qref.shape_id,
                geometry_id=geometry_id,
                node_type=node_type,
                eligible_ids=set(candidates["ids"]),
            )
            candidate_report = {
                "sources": candidates["sources"],
                "total": candidates["total"],
            }
            resolved_execution = "hybrid"
        if score_mode in (ROLE_ADDITIVE, BRIDGE_ONLY):
            ranked, pairs = exact_rank_structural(
                reader,
                qref,
                docs,
                score_mode=score_mode,
                tension_mode=mode,
                weights=self.config.role_weights,
                pair_budget=self.config.recursive_pair_budget,
            )
        else:
            ranked, pairs = exact_rank_geometric(
                reader,
                qref,
                query_units,
                docs,
                score_mode=score_mode,
                tension_mode=mode,
            )
        if not include_nonpositive:
            ranked = [item for item in ranked if item["score"] > 0.0]
        ranked = ranked[:top_k]
        docs_by_id = {str(doc["_id"]): doc for doc in docs}
        selected = [
            docs_by_id[item["id"]] for item in ranked if item["id"] in docs_by_id
        ]
        cm_views: dict[str, dict[str, Any]] = {}
        views = self._chord_views(selected, cm_views, include_attestations)
        results: list[dict[str, Any]] = []
        for item in ranked:
            view = views.get(str(item["id"]))
            if view is None:
                continue
            view["score"] = item["score"]
            view["score_mode"] = score_mode
            view["components"] = item["components"]
            view["tension_compatibility"] = item["components"].get("tension_k")
            results.append(view)
        return {
            "execution": resolved_execution,
            "score_mode": score_mode,
            "tension_mode": mode,
            "score_version": SCORE_VERSION,
            "geometry_id": geometry_id,
            "node_type": node_type,
            "eligible": eligible,
            "candidates": len(docs),
            "candidate_sources": candidate_report,
            "pairs": pairs,
            "results": results,
        }

    def get_relation(
        self,
        relation_id: str,
        *,
        expand_depth: int = 0,
        include_attestations: bool = False,
    ) -> dict[str, Any]:
        with self._gate.request():
            view = get_relation_view(
                self.nodes, relation_id, expand_depth=int(expand_depth)
            )
            if view is None:
                raise RelationSearchError(f"relation {relation_id} not found")
            if include_attestations:
                view["attestations"] = self._attestations_for(relation_id)
            return view

    def parents(
        self, relation_id: str, *, role: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._gate.request():
            return _parents(
                self.nodes, relation_id, role=role, limit=int(limit)
            )

    def expand_relation(
        self,
        relation_id: str,
        *,
        max_depth: int = 2,
        max_nodes: int = 200,
    ) -> dict[str, Any]:
        with self._gate.request():
            return _expand_relation(
                self.nodes,
                relation_id,
                max_depth=int(max_depth),
                max_nodes=int(max_nodes),
            )

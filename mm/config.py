"""Configuration loading and validation for the flat build."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mm.ids import H
from mm.sketch import SketchN

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "flat-v1.json"

SYSTEM_DATABASES = {"admin", "config", "local"}
PROTECTED_DATABASES = {"barygraph_poc"}


@dataclass(frozen=True)
class MongoSettings:
    uri: str
    database: str
    nodes: str
    attestations: str
    meta: str
    quarantine: str


@dataclass(frozen=True)
class Config:
    path: Path
    raw: dict[str, Any]
    schema_version: str
    id_scheme: str
    mongo: MongoSettings
    normalization: dict[str, Any]
    embedding: dict[str, Any]
    embedding_io: dict[str, Any]
    embedding_cache_path: Path
    sketch: dict[str, Any]
    node_types: dict[str, Any]
    vector_fields: dict[str, str]
    source_path: Path
    config_sha: str
    authored_path: Path | None = None

    # --- mm-v2 additions (defaults keep flat-v1 loadable) ---
    is_v2: bool = False
    structural_meta_version: str = "ordered3-v1"
    embedding_dimensions: int = 1024
    incremental_centering: str = "freeze_active_mu"
    cm_weighting: str = "uniform"
    base_sketch: dict[str, Any] = field(default_factory=dict)
    meta_sketch: dict[str, Any] = field(default_factory=dict)
    base_tension_sketch: dict[str, Any] = field(default_factory=dict)
    meta_tension_sketch: dict[str, Any] = field(default_factory=dict)
    tension_basis: str = "tau2-tensor-square-v1"
    norm_floor: float = 1e-12
    meta_max_depth: int = 12
    tension_similarity: str = "axis-compatible-v1"
    score_version: str = "role-additive-v1"
    role_weights: tuple[float, float, float] = (0.25, 0.5, 0.25)
    exact_scan_threshold: int = 50_000
    recursive_pair_budget: int = 200_000
    sketch_candidates: int = 200
    tension_sketch_candidates: int = 200
    cm_candidates_per_role: int = 40
    child_candidates_per_role: int = 20
    candidate_id_cap: int = 50_000
    ann_num_candidates_multiplier: int = 20
    expand_max_depth: int = 2
    expand_max_nodes: int = 200
    legacy_snapshot_policy: str = "strict"
    legacy_missing_tension: str = "backfill_unknown_with_provenance"
    model_fingerprint: str | None = None

    @property
    def source_paths(self) -> list[Path]:
        """Snapshot files in read order: primary source, then authored overlay."""
        paths = [self.source_path]
        if self.authored_path is not None:
            paths.append(self.authored_path)
        return paths

    def meta_seed(self) -> dict[str, Any]:
        """Fields that describe the vector/identity configuration."""
        return {
            "schema_version": self.schema_version,
            "id_scheme": self.id_scheme,
            "normalization": self.normalization,
            "embedding": self.embedding,
            "sketch": self.sketch,
            "node_types": self.node_types,
            "vector_fields": self.vector_fields,
        }

    def validate_database(self) -> None:
        if self.mongo.database in SYSTEM_DATABASES:
            raise ValueError(f"refusing to use system database {self.mongo.database!r}")
        if self.mongo.database in PROTECTED_DATABASES:
            raise ValueError(
                f"refusing to write to protected BaryGraph database "
                f"{self.mongo.database!r}; use model_memory"
            )

    # --- mm-v2 geometry and search configuration ---------------------------

    @property
    def profiles(self) -> dict[str, dict[str, Any]]:
        """The four sketch profiles, keyed by channel."""
        return {
            "base": self.base_sketch,
            "meta": self.meta_sketch,
            "base_tension": self.base_tension_sketch,
            "meta_tension": self.meta_tension_sketch,
        }

    def _profile_sketcher(self, profile: dict[str, Any]) -> SketchN:
        dims = profile.get("factor_dims")
        if dims is None:
            d = int(profile.get("d", self.embedding_dimensions))
            dims = [d, d, d]
        return SketchN(
            [int(dim) for dim in dims],
            int(profile["m"]),
            [int(seed) for seed in profile["seeds"]],
        )

    def profile_fingerprints(self) -> dict[str, str]:
        """Pin each profile's maps by hash, not only by seed (§5.2, §10)."""
        return {
            name: self._profile_sketcher(profile).fingerprint()
            for name, profile in self.profiles.items()
            if profile
        }

    def geometry_payload(
        self,
        *,
        model_fingerprint: str | None = None,
        mu_sha: str | None = None,
    ) -> dict[str, Any]:
        """Inputs covered by ``geometry_id`` (plan §5.1).

        Content IDs never include this; it versions one geometry generation.
        """
        return {
            "substrate": "mm-v2",
            "embedding_dimensions": self.embedding_dimensions,
            "embedding_fingerprint": model_fingerprint or self.model_fingerprint,
            "mu_sha": mu_sha,
            "normalization": self.normalization,
            "incremental_centering": self.incremental_centering,
            "cm_weighting": self.cm_weighting,
            "profiles": self.profiles,
            "profile_fingerprints": self.profile_fingerprints(),
            "tension_basis": self.tension_basis,
            "norm_floor": self.norm_floor,
        }

    def geometry_id(
        self,
        *,
        model_fingerprint: str | None = None,
        mu_sha: str | None = None,
    ) -> str:
        return H(
            "geometry",
            self.geometry_payload(
                model_fingerprint=model_fingerprint, mu_sha=mu_sha
            ),
        )

    def search_config_payload(self) -> dict[str, Any]:
        """Ranking configuration; changes here never change content IDs."""
        return {
            "score_version": self.score_version,
            "tension_similarity": self.tension_similarity,
            "role_weights": list(self.role_weights),
            "exact_scan_threshold": self.exact_scan_threshold,
            "recursive_pair_budget": self.recursive_pair_budget,
            "sketch_candidates": self.sketch_candidates,
            "tension_sketch_candidates": self.tension_sketch_candidates,
            "cm_candidates_per_role": self.cm_candidates_per_role,
            "child_candidates_per_role": self.child_candidates_per_role,
            "candidate_id_cap": self.candidate_id_cap,
            "ann_num_candidates_multiplier": self.ann_num_candidates_multiplier,
            "expand_max_depth": self.expand_max_depth,
            "expand_max_nodes": self.expand_max_nodes,
        }

    def search_config_sha(self) -> str:
        return H("search-config", self.search_config_payload())


def _require(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ValueError(f"missing {context}.{key}")
    return mapping[key]


def _env_or(value: str | None, env_name: str | None, default: str) -> str:
    if value:
        return value
    if env_name:
        from_env = os.environ.get(env_name)
        if from_env:
            return from_env
    return default


def _env_int(value: Any, env_name: str | None, default: int) -> int:
    if value is not None:
        return int(value)
    if env_name:
        from_env = os.environ.get(env_name)
        if from_env:
            return int(from_env)
    return default


def _env_float(value: Any, env_name: str | None, default: float) -> float:
    if value is not None:
        return float(value)
    if env_name:
        from_env = os.environ.get(env_name)
        if from_env:
            return float(from_env)
    return default


def _require_int(
    raw: dict[str, Any], key: str, default: int, *, minimum: int | None = None
) -> int:
    value = raw.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"config.{key} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"config.{key} must be >= {minimum}")
    return int(value)


def _require_float(
    raw: dict[str, Any], key: str, default: float, *, positive: bool = False
) -> float:
    value = raw.get(key, default)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"config.{key} must be a number")
    value = float(value)
    if positive and value <= 0:
        raise ValueError(f"config.{key} must be positive")
    return value


def _role_weights(raw: dict[str, Any]) -> tuple[float, float, float]:
    weights = raw.get("role_weights", [0.25, 0.5, 0.25])
    if (
        not isinstance(weights, (list, tuple))
        or len(weights) != 3
        or any(
            not isinstance(w, (int, float)) or isinstance(w, bool)
            for w in weights
        )
    ):
        raise ValueError("config.role_weights must contain three numbers")
    values = tuple(float(w) for w in weights)
    if any(w < 0 for w in values):
        raise ValueError("config.role_weights must be non-negative")
    if abs(sum(values) - 1.0) > 1e-9:
        raise ValueError("config.role_weights must sum to 1")
    return values  # type: ignore[return-value]


def _seed_list(seeds: Any, count: int, context: str) -> list[int]:
    if (
        not isinstance(seeds, list)
        or len(seeds) != count
        or any(not isinstance(s, int) or isinstance(s, bool) for s in seeds)
        or len(set(seeds)) != count
    ):
        raise ValueError(f"{context} must contain {count} distinct integers")
    return [int(s) for s in seeds]


def _validate_flat_sketch(sketch: dict[str, Any]) -> None:
    m = sketch.get("m")
    if not isinstance(m, int) or isinstance(m, bool) or m <= 0:
        raise ValueError("config.sketch.m must be a positive integer")
    if sketch.get("kind") != "tensor_sketch_3":
        raise ValueError("config.sketch.kind must be tensor_sketch_3")
    _seed_list(sketch.get("seeds"), 3, "config.sketch.seeds")


def _validate_flat_node_types(
    node_types: dict[str, Any], vector_fields: dict[str, Any]
) -> None:
    expected_levels = {"term": 15, "cm": 14, "chord": 13}
    for node_type, expected_level in expected_levels.items():
        if node_types.get(node_type) != expected_level:
            raise ValueError(
                f"config.node_types.{node_type} must be {expected_level}"
            )
    mb_levels = node_types.get("mb")
    if (
        not isinstance(mb_levels, list)
        or len(mb_levels) != 2
        or mb_levels[0] != 12
        or mb_levels[1] != 1
    ):
        raise ValueError("config.node_types.mb must be [12, 1]")
    expected_vector_fields = {
        "term": "vector",
        "cm": "vector",
        "chord": "sketch",
        "mb": "sketch",
    }
    for node_type, field in expected_vector_fields.items():
        if vector_fields.get(node_type) != field:
            raise ValueError(
                f"config.vector_fields.{node_type} must be {field!r}"
            )


def _default_v2_scalars(
    raw: dict[str, Any], *, dimension: int
) -> dict[str, Any]:
    """Parse the scalar knobs shared by flat-v1 (defaults) and mm-v2."""
    embedding_dimensions = _require_int(
        raw, "embedding_dimensions", dimension, minimum=1
    )
    if embedding_dimensions != dimension:
        raise ValueError(
            "config.embedding_dimensions must match config.embedding.d"
        )
    meta_max_depth = _require_int(raw, "meta_max_depth", 12, minimum=1)
    if meta_max_depth > 12:
        raise ValueError("config.meta_max_depth must be <= 12")
    return {
        "structural_meta_version": str(
            raw.get("structural_meta_version", "ordered3-v1")
        ),
        "embedding_dimensions": embedding_dimensions,
        "incremental_centering": str(
            raw.get("incremental_centering", "freeze_active_mu")
        ),
        "cm_weighting": str(raw.get("cm_weighting", "uniform")),
        "tension_basis": str(
            raw.get("tension_basis", "tau2-tensor-square-v1")
        ),
        "norm_floor": _require_float(raw, "norm_floor", 1e-12, positive=True),
        "meta_max_depth": meta_max_depth,
        "tension_similarity": str(
            raw.get("tension_similarity", "axis-compatible-v1")
        ),
        "score_version": str(raw.get("score_version", "role-additive-v1")),
        "role_weights": _role_weights(raw),
        "exact_scan_threshold": _require_int(
            raw, "exact_scan_threshold", 50_000, minimum=1
        ),
        "recursive_pair_budget": _require_int(
            raw, "recursive_pair_budget", 200_000, minimum=1
        ),
        "sketch_candidates": _require_int(
            raw, "sketch_candidates", 200, minimum=1
        ),
        "tension_sketch_candidates": _require_int(
            raw, "tension_sketch_candidates", 200, minimum=1
        ),
        "cm_candidates_per_role": _require_int(
            raw, "cm_candidates_per_role", 40, minimum=1
        ),
        "child_candidates_per_role": _require_int(
            raw, "child_candidates_per_role", 20, minimum=1
        ),
        "candidate_id_cap": _require_int(
            raw, "candidate_id_cap", 50_000, minimum=1
        ),
        "ann_num_candidates_multiplier": _require_int(
            raw, "ann_num_candidates_multiplier", 20, minimum=1
        ),
        "expand_max_depth": _require_int(
            raw, "expand_max_depth", 2, minimum=0
        ),
        "expand_max_nodes": _require_int(
            raw, "expand_max_nodes", 200, minimum=1
        ),
        "legacy_snapshot_policy": str(
            raw.get("legacy_snapshot_policy", "strict")
        ),
        "legacy_missing_tension": str(
            raw.get("legacy_missing_tension", "backfill_unknown_with_provenance")
        ),
    }


def _validate_profile(
    profile: Any,
    context: str,
    *,
    expected_dims: list[int] | None = None,
    expected_m: int | None = None,
) -> dict[str, Any]:
    if not isinstance(profile, dict):
        raise ValueError(f"{context} must be an object")
    m = profile.get("m")
    if not isinstance(m, int) or isinstance(m, bool) or m <= 0:
        raise ValueError(f"{context}.m must be a positive integer")
    if "factor_dims" in profile:
        dims_raw = profile["factor_dims"]
        if (
            not isinstance(dims_raw, list)
            or not dims_raw
            or any(
                not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0
                for dim in dims_raw
            )
        ):
            raise ValueError(f"{context}.factor_dims must be positive integers")
        dims = [int(dim) for dim in dims_raw]
    else:
        d = profile.get("d")
        if not isinstance(d, int) or isinstance(d, bool) or d <= 0:
            raise ValueError(f"{context}.d must be a positive integer")
        dims = [int(d), int(d), int(d)]
    seeds = _seed_list(profile.get("seeds"), len(dims), f"{context}.seeds")
    if expected_dims is not None and dims != expected_dims:
        raise ValueError(f"{context} factor dimensions must be {expected_dims}")
    if expected_m is not None and int(m) != int(expected_m):
        raise ValueError(f"{context}.m must be {expected_m}")
    normalized: dict[str, Any] = {"m": int(m), "seeds": seeds}
    if "factor_dims" in profile:
        normalized["factor_dims"] = dims
    else:
        normalized["d"] = dims[0]
    return normalized


def _validate_v2_config(
    raw: dict[str, Any],
    base_sketch_raw: dict[str, Any],
    dimension: int,
    node_types: dict[str, Any],
    vector_fields: dict[str, Any],
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    scalars = _default_v2_scalars(raw, dimension=dimension)
    if scalars["structural_meta_version"] != "ordered3-v1":
        raise ValueError("config.structural_meta_version must be ordered3-v1")
    if scalars["tension_basis"] != "tau2-tensor-square-v1":
        raise ValueError("config.tension_basis must be tau2-tensor-square-v1")
    if scalars["incremental_centering"] != "freeze_active_mu":
        raise ValueError(
            "config.incremental_centering must be freeze_active_mu"
        )
    if scalars["cm_weighting"] != "uniform":
        raise ValueError("config.cm_weighting must be uniform")

    base = _validate_profile(
        base_sketch_raw,
        "config.base_sketch",
        expected_dims=[dimension, dimension, dimension],
    )
    meta = _validate_profile(
        _require(raw, "meta_sketch", "config"),
        "config.meta_sketch",
        expected_dims=[base["m"], base["m"], base["m"]],
        expected_m=base["m"],
    )
    base_tension = _validate_profile(
        _require(raw, "base_tension_sketch", "config"),
        "config.base_tension_sketch",
        expected_dims=[dimension, dimension, dimension, 4, 4],
        expected_m=base["m"],
    )
    meta_tension = _validate_profile(
        _require(raw, "meta_tension_sketch", "config"),
        "config.meta_tension_sketch",
        expected_dims=[meta["m"], meta["m"], meta["m"], 4, 4],
        expected_m=meta["m"],
    )

    expected_levels = {"term": 15, "cm": 14, "chord": 13}
    for node_type, expected_level in expected_levels.items():
        if node_types.get(node_type) != expected_level:
            raise ValueError(
                f"config.node_types.{node_type} must be {expected_level}"
            )
    meta_type = node_types.get("meta_chord")
    if (
        not isinstance(meta_type, dict)
        or meta_type.get("base_level") != 13
        or meta_type.get("max_depth") != scalars["meta_max_depth"]
    ):
        raise ValueError(
            "config.node_types.meta_chord must be "
            "{base_level: 13, max_depth: <meta_max_depth>}"
        )
    if "mb" in node_types and node_types.get("mb") != [12, 1]:
        raise ValueError("config.node_types.mb must be [12, 1] when present")

    expected_vector_fields = {
        "term": "vector",
        "cm": "vector",
        "chord": "sketch",
        "meta_chord": "sketch",
    }
    for node_type, field in expected_vector_fields.items():
        if vector_fields.get(node_type) != field:
            raise ValueError(
                f"config.vector_fields.{node_type} must be {field!r}"
            )
    if "mb" in vector_fields and vector_fields.get("mb") != "sketch":
        raise ValueError("config.vector_fields.mb must be 'sketch' when present")

    sketch_view = {"kind": "tensor_sketch_3", **base}
    return sketch_view, meta, base_tension, meta_tension, scalars


def load_config(
    path: str | Path | None = None,
    *,
    uri: str | None = None,
    database: str | None = None,
    source_path: str | None = None,
    authored_path: str | None = None,
) -> Config:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw = json.loads(config_path.read_text(encoding="utf-8"))

    schema_version = str(_require(raw, "schema_version", "config"))
    id_scheme = str(_require(raw, "id_scheme", "config"))

    mongo_raw = _require(raw, "mongo", "config")
    if not isinstance(mongo_raw, dict):
        raise ValueError("config.mongo must be an object")
    collections = _require(mongo_raw, "collections", "config.mongo")
    if not isinstance(collections, dict):
        raise ValueError("config.mongo.collections must be an object")

    resolved_uri = _env_or(
        uri,
        mongo_raw.get("uri_env"),
        str(_require(mongo_raw, "default_uri", "config.mongo")),
    )
    resolved_db = _env_or(
        database,
        mongo_raw.get("database_env"),
        str(_require(mongo_raw, "default_database", "config.mongo")),
    )

    collection_names = {
        "nodes": str(_require(collections, "nodes", "config.mongo.collections")),
        "attestations": str(
            _require(collections, "attestations", "config.mongo.collections")
        ),
        "meta": str(_require(collections, "meta", "config.mongo.collections")),
        "quarantine": str(
            _require(collections, "quarantine", "config.mongo.collections")
        ),
    }
    if len(set(collection_names.values())) != len(collection_names):
        raise ValueError("config.mongo.collections names must be distinct")
    if not all(collection_names.values()):
        raise ValueError("config.mongo.collections names must be non-empty")

    normalization = _require(raw, "normalization", "config")
    embedding = _require(raw, "embedding", "config")
    embedding_io_raw = raw.get("embedding_io", {})
    is_v2 = schema_version == "mm-v2"
    sketch = _require(raw, "base_sketch" if is_v2 else "sketch", "config")
    node_types = _require(raw, "node_types", "config")
    vector_fields = _require(raw, "vector_fields", "config")
    source_raw = _require(raw, "source", "config")

    if not isinstance(normalization, dict):
        raise ValueError("config.normalization must be an object")
    if not isinstance(embedding, dict):
        raise ValueError("config.embedding must be an object")
    if not isinstance(embedding_io_raw, dict):
        raise ValueError("config.embedding_io must be an object")
    if not isinstance(sketch, dict):
        raise ValueError("config.sketch must be an object")
    if not isinstance(node_types, dict):
        raise ValueError("config.node_types must be an object")
    if not isinstance(vector_fields, dict):
        raise ValueError("config.vector_fields must be an object")
    if not isinstance(source_raw, dict):
        raise ValueError("config.source must be an object")

    d = embedding.get("d")
    if not isinstance(d, int) or d <= 0:
        raise ValueError("config.embedding.d must be a positive integer")
    if not isinstance(embedding.get("model"), str) or not embedding["model"]:
        raise ValueError("config.embedding.model must be a non-empty string")

    embedding_url = _env_or(
        None,
        embedding_io_raw.get("url_env"),
        str(embedding_io_raw.get("url", "http://127.0.0.1:11435")),
    )
    embed_batch_size = _env_int(
        embedding_io_raw.get("batch_size"),
        embedding_io_raw.get("batch_size_env"),
        32,
    )
    embed_num_thread = _env_int(
        embedding_io_raw.get("num_thread"),
        embedding_io_raw.get("num_thread_env"),
        2,
    )
    embed_num_gpu = _env_int(embedding_io_raw.get("num_gpu"), None, 999)
    embed_timeout = _env_float(
        embedding_io_raw.get("timeout_seconds"), None, 600.0
    )
    embed_retries = _env_int(embedding_io_raw.get("retries"), None, 3)
    keep_alive = str(embedding_io_raw.get("keep_alive", "6h"))
    cache_value = _env_or(
        None,
        embedding_io_raw.get("cache_path_env"),
        str(embedding_io_raw.get("cache_path", "cache/term_embeddings.sqlite")),
    )
    cache_path = Path(cache_value).expanduser()
    if not cache_path.is_absolute():
        cache_path = PROJECT_ROOT / cache_path
    embedding_io = {
        "url": embedding_url.rstrip("/"),
        "batch_size": embed_batch_size,
        "num_thread": embed_num_thread,
        "num_gpu": embed_num_gpu,
        "timeout_seconds": embed_timeout,
        "retries": embed_retries,
        "keep_alive": keep_alive,
        "cache_path": str(cache_path),
    }
    if not embedding_url.startswith(("http://", "https://")):
        raise ValueError("config.embedding_io.url must be an HTTP(S) URL")
    if embed_batch_size <= 0:
        raise ValueError("config.embedding_io.batch_size must be positive")
    if embed_num_thread <= 0:
        raise ValueError("config.embedding_io.num_thread must be positive")
    if embed_timeout <= 0:
        raise ValueError("config.embedding_io.timeout_seconds must be positive")
    if embed_retries < 1:
        raise ValueError("config.embedding_io.retries must be at least 1")

    if is_v2:
        (
            sketch,
            meta_sketch,
            base_tension_sketch,
            meta_tension_sketch,
            v2,
        ) = _validate_v2_config(raw, sketch, d, node_types, vector_fields)
        base_sketch = {key: value for key, value in sketch.items() if key != "kind"}
    else:
        _validate_flat_sketch(sketch)
        _validate_flat_node_types(node_types, vector_fields)
        base_sketch = sketch
        meta_sketch = {}
        base_tension_sketch = {}
        meta_tension_sketch = {}
        v2 = _default_v2_scalars(raw, dimension=d)

    source_default = str(_require(source_raw, "default_path", "config.source"))
    resolved_source = Path(
        _env_or(source_path, source_raw.get("path_env"), source_default)
    ).expanduser()

    authored_default = source_raw.get("authored_path")
    if authored_default is not None and not isinstance(authored_default, str):
        raise ValueError("config.source.authored_path must be a string")
    resolved_authored: Path | None = None
    authored_raw = _env_or(
        authored_path,
        source_raw.get("authored_path_env"),
        authored_default or "",
    )
    if authored_raw:
        resolved_authored = Path(authored_raw).expanduser()
        if not resolved_authored.is_absolute():
            resolved_authored = PROJECT_ROOT / resolved_authored

    mongo = MongoSettings(
        uri=resolved_uri,
        database=resolved_db,
        nodes=collection_names["nodes"],
        attestations=collection_names["attestations"],
        meta=collection_names["meta"],
        quarantine=collection_names["quarantine"],
    )

    if is_v2:
        hash_payload = {
            "schema_version": schema_version,
            "id_scheme": id_scheme,
            "structural_meta_version": v2["structural_meta_version"],
            "normalization": normalization,
            "embedding": embedding,
            "base_sketch": base_sketch,
            "meta_sketch": meta_sketch,
            "base_tension_sketch": base_tension_sketch,
            "meta_tension_sketch": meta_tension_sketch,
            "tension_basis": v2["tension_basis"],
            "node_types": node_types,
            "vector_fields": vector_fields,
        }
    else:
        # Kept byte-for-byte with flat-v1 so the live config_sha is unchanged.
        hash_payload = {
            "schema_version": schema_version,
            "id_scheme": id_scheme,
            "normalization": normalization,
            "embedding": embedding,
            "sketch": sketch,
            "node_types": node_types,
            "vector_fields": vector_fields,
        }
    config = Config(
        path=config_path,
        raw=raw,
        schema_version=schema_version,
        id_scheme=id_scheme,
        mongo=mongo,
        normalization=normalization,
        embedding=embedding,
        embedding_io=embedding_io,
        embedding_cache_path=cache_path,
        sketch=sketch,
        node_types=node_types,
        vector_fields=vector_fields,
        source_path=resolved_source,
        config_sha=H("config", hash_payload),
        authored_path=resolved_authored,
        is_v2=is_v2,
        structural_meta_version=v2["structural_meta_version"],
        embedding_dimensions=v2["embedding_dimensions"],
        incremental_centering=v2["incremental_centering"],
        cm_weighting=v2["cm_weighting"],
        base_sketch=base_sketch,
        meta_sketch=meta_sketch,
        base_tension_sketch=base_tension_sketch,
        meta_tension_sketch=meta_tension_sketch,
        tension_basis=v2["tension_basis"],
        norm_floor=v2["norm_floor"],
        meta_max_depth=v2["meta_max_depth"],
        tension_similarity=v2["tension_similarity"],
        score_version=v2["score_version"],
        role_weights=v2["role_weights"],
        exact_scan_threshold=v2["exact_scan_threshold"],
        recursive_pair_budget=v2["recursive_pair_budget"],
        sketch_candidates=v2["sketch_candidates"],
        tension_sketch_candidates=v2["tension_sketch_candidates"],
        cm_candidates_per_role=v2["cm_candidates_per_role"],
        child_candidates_per_role=v2["child_candidates_per_role"],
        candidate_id_cap=v2["candidate_id_cap"],
        ann_num_candidates_multiplier=v2["ann_num_candidates_multiplier"],
        expand_max_depth=v2["expand_max_depth"],
        expand_max_nodes=v2["expand_max_nodes"],
        legacy_snapshot_policy=v2["legacy_snapshot_policy"],
        legacy_missing_tension=v2["legacy_missing_tension"],
        model_fingerprint=embedding.get("fingerprint")
        if embedding.get("fingerprint") not in (None, "", "auto")
        else None,
    )
    config.validate_database()
    return config

"""Configuration loading and validation for the flat build."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mm.ids import H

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
    sketch = _require(raw, "sketch", "config")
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

    m = sketch.get("m")
    if not isinstance(m, int) or m <= 0:
        raise ValueError("config.sketch.m must be a positive integer")
    if sketch.get("kind") != "tensor_sketch_3":
        raise ValueError("config.sketch.kind must be tensor_sketch_3")
    seeds = sketch.get("seeds")
    if (
        not isinstance(seeds, list)
        or len(seeds) != 3
        or any(not isinstance(s, int) for s in seeds)
        or len(set(seeds)) != 3
    ):
        raise ValueError("config.sketch.seeds must contain three distinct integers")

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
    )
    config.validate_database()
    return config

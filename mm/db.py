"""MongoDB connection and bootstrap helpers."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterable
from typing import Any, TypeVar

from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import CollectionInvalid, OperationFailure, PyMongoError

# Build stages write large vector-bearing batches while mongot indexes them.
# A 5 s socket timeout is too tight under that load, so stages connect with a
# generous timeout and retry transient write failures.
BUILD_TIMEOUT_MS = 120_000

T = TypeVar("T")


def scan_ids(collection: Any, query: dict[str, Any] | None = None) -> set[Any]:
    """Read unique document IDs via batches, without distinct's 16 MB cap.

    Only IDs cross the wire, never vector payloads. Consume the cursor inside
    the call so callers can retry the entire scan if a getMore fails.
    """
    cursor = collection.find(query or {}, {"_id": 1}).batch_size(2_000)
    try:
        return {doc["_id"] for doc in cursor}
    finally:
        cursor.close()


def retry_mongo(
    operation: Callable[[], T],
    *,
    attempts: int = 4,
    base_delay: float = 2.0,
    label: str = "mongo operation",
) -> T:
    """Run ``operation`` and retry transient PyMongo failures.

    Writes issued by the build stages are idempotent upserts, so retrying a
    timed-out batch is safe.
    """
    last: PyMongoError | None = None
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except PyMongoError as exc:
            # A size-limit failure is deterministic; waiting cannot fix it.
            if isinstance(exc, OperationFailure) and exc.code == 31299:
                raise
            last = exc
            if attempt == attempts:
                break
            delay = base_delay * (2 ** (attempt - 1))
            print(
                f"{label} failed (attempt {attempt}/{attempts}): {exc}; "
                f"retrying in {delay:.0f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    assert last is not None
    raise last


def connect(uri: str, *, timeout_ms: int = 5_000, max_pool_size: int = 10) -> MongoClient:
    client = MongoClient(
        uri,
        serverSelectionTimeoutMS=timeout_ms,
        connectTimeoutMS=timeout_ms,
        socketTimeoutMS=timeout_ms,
        maxPoolSize=max_pool_size,
        appname="model-memory-flat",
    )
    client.admin.command("ping")
    return client


def ensure_collections(
    db: Database[Any], names: Iterable[str]
) -> dict[str, str]:
    """Create missing collections and report their state.

    Returns a mapping of collection name to ``created`` or ``existing``.
    """
    existing = set(db.list_collection_names())
    result: dict[str, str] = {}
    for name in names:
        if name in existing:
            result[name] = "existing"
            continue
        try:
            db.create_collection(name)
            result[name] = "created"
        except CollectionInvalid:
            result[name] = "existing"
        except OperationFailure as exc:
            # NamespaceExists can race with another process.
            if exc.code == 48:
                result[name] = "existing"
            else:
                raise
    return result


def server_summary(client: MongoClient) -> dict[str, Any]:
    status = client.admin.command("serverStatus")
    return {
        "version": status.get("version"),
        "host": status.get("host"),
        "uptime_seconds": status.get("uptime"),
    }

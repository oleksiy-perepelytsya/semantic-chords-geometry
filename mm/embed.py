"""Ollama embeddings and a resumable SQLite cache.

The cache stores raw (unit-normalised) model output.  Centering is applied by
the graph stage, not the cache, because `mu` changes when the current corpus
changes.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from mm.vectors import l2_normalise

_RETRY_BACKOFF_BASE = 5
_RETRY_BACKOFF_MAX = 60


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    model: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        ...


class OllamaEmbedder:
    def __init__(
        self,
        *,
        url: str,
        model: str,
        dim: int,
        batch_size: int = 32,
        num_thread: int = 2,
        num_gpu: int = 999,
        timeout_seconds: float = 600.0,
        retries: int = 3,
        keep_alive: str = "6h",
    ) -> None:
        self.model = model
        self.dim = dim
        self.batch_size = max(1, int(batch_size))
        self.num_thread = max(1, int(num_thread))
        self.num_gpu = int(num_gpu)
        self.timeout_seconds = float(timeout_seconds)
        self.retries = max(1, int(retries))
        self.keep_alive = keep_alive
        self._url = url.rstrip("/") + "/api/embed"

    def _request(self, texts: Sequence[str]) -> list[np.ndarray]:
        payload = json.dumps(
            {
                "model": self.model,
                "input": list(texts),
                "keep_alive": self.keep_alive,
                "options": {
                    "num_thread": self.num_thread,
                    "num_gpu": self.num_gpu,
                },
            },
            ensure_ascii=False,
        ).encode("utf-8")
        request = urllib.request.Request(
            self._url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout_seconds
            ) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            # 4xx other than rate limiting is a configuration/model problem;
            # retrying only wastes hours.
            if 400 <= exc.code < 500 and exc.code != 429:
                raise EmbeddingError(
                    f"Ollama HTTP {exc.code}: {detail}"
                ) from exc
            raise

        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            raise EmbeddingError("Ollama returned non-JSON response") from exc

        raw = data.get("embeddings")
        if not isinstance(raw, list) or len(raw) != len(texts):
            raise EmbeddingError(
                f"Ollama returned {len(raw) if isinstance(raw, list) else '?'} "
                f"vectors for {len(texts)} inputs"
            )

        out: list[np.ndarray] = []
        for index, vector in enumerate(raw):
            arr = np.asarray(vector, dtype=np.float32)
            if arr.shape != (self.dim,):
                raise EmbeddingError(
                    f"embedding {index} has shape {arr.shape}, expected ({self.dim},)"
                )
            if not np.isfinite(arr).all():
                raise EmbeddingError(f"embedding {index} contains non-finite values")
            out.append(l2_normalise(arr))
        return out

    def _embed_batch(self, texts: Sequence[str]) -> list[np.ndarray]:
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                return self._request(texts)
            except EmbeddingError:
                raise
            except (
                urllib.error.URLError,
                TimeoutError,
                OSError,
                ValueError,
                EmbeddingError,
            ) as exc:
                last_error = exc
                if attempt + 1 < self.retries:
                    wait = min(
                        _RETRY_BACKOFF_BASE * (2**attempt), _RETRY_BACKOFF_MAX
                    )
                    print(
                        f"embed retry {attempt + 1}/{self.retries} "
                        f"after {wait}s: {exc}",
                        flush=True,
                    )
                    time.sleep(wait)
        raise EmbeddingError(
            f"embedding batch failed after {self.retries} attempts: {last_error}"
        ) from last_error

    def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        if not texts:
            return []
        out: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            out.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return out


def resolve_model_fingerprint(
    base_url: str, model: str, *, timeout: float = 10.0
) -> str | None:
    """Resolve the model artifact digest through the Ollama tags endpoint.

    An alias can be re-pointed at different weights, so a cache must bind to
    the resolved digest rather than the name.  Returns ``None`` when the
    endpoint is unreachable or the model is absent.
    """
    base = base_url.rstrip("/")
    if base.endswith("/api/embed"):
        base = base[: -len("/api/embed")]
    url = base + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.loads(response.read())
    except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError):
        return None
    for item in payload.get("models", []):
        if item.get("name") == model or item.get("model") == model:
            digest = item.get("digest")
            if isinstance(digest, str) and digest:
                return "sha256:" + digest
    return None


class EmbeddingCache:
    """SQLite cache keyed by ``sha256(model + "\0" + norm)``.

    When ``model_fingerprint`` is supplied, reads and writes are additionally
    scoped to that resolved digest.  ``adopt_existing`` stamps rows written
    under the alias before fingerprinting (the caller must have verified the
    alias still resolves to that digest), so an existing cache is reused rather
    than re-embedded.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        model: str,
        dim: int,
        read_only: bool = False,
        model_fingerprint: str | None = None,
        adopt_existing: bool = False,
        adoption_provenance: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.model = model
        self.dim = dim
        self.read_only = read_only
        self.model_fingerprint = model_fingerprint
        self.adopted = 0
        self.connection: sqlite3.Connection | None = None
        self._has_fingerprint = False

        if adopt_existing and not adoption_provenance:
            raise ValueError(
                "cache adoption requires explicit provenance; an alias digest "
                "alone does not verify which model produced existing vectors"
            )

        if read_only and not self.path.exists():
            return
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path)
            self.connection.execute("PRAGMA journal_mode = WAL")
            self.connection.execute("PRAGMA synchronous = NORMAL")
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS term_vectors (
                  key         TEXT PRIMARY KEY,
                  norm        TEXT NOT NULL,
                  model       TEXT NOT NULL,
                  dim         INTEGER NOT NULL,
                  vector      BLOB NOT NULL,
                  updated_at  TEXT NOT NULL,
                  fingerprint TEXT
                )
                """
            )
            self.connection.commit()
            if not self._column_exists("fingerprint"):
                self.connection.execute(
                    "ALTER TABLE term_vectors ADD COLUMN fingerprint TEXT"
                )
                self.connection.commit()
            self._has_fingerprint = True
            if model_fingerprint and adopt_existing:
                self.adopted = self._adopt(adoption_provenance)
        else:
            uri = f"file:{self.path.as_posix()}?mode=ro"
            self.connection = sqlite3.connect(uri, uri=True)
            self._has_fingerprint = self._column_exists("fingerprint")

    def _adopt(self, provenance: str) -> int:
        """Re-key alias-only rows under the resolved fingerprint.

        Rewriting the key (which now includes the fingerprint) keeps distinct
        model generations from colliding in one cache.  The caller must have
        recorded ``provenance`` for why the existing vectors are trusted.
        """
        if self.connection is None:
            return 0
        rows = self.connection.execute(
            """
            SELECT key, norm, vector, updated_at FROM term_vectors
            WHERE model = ? AND dim = ?
              AND (fingerprint IS NULL OR fingerprint = '')
            """,
            (self.model, self.dim),
        ).fetchall()
        adopted = 0
        for old_key, norm, blob, updated_at in rows:
            new_key = self._key(norm)
            self.connection.execute(
                """
                INSERT OR REPLACE INTO term_vectors
                  (key, norm, model, dim, vector, updated_at, fingerprint)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (new_key, norm, self.model, self.dim, blob, updated_at, self.model_fingerprint),
            )
            if new_key != old_key:
                self.connection.execute(
                    "DELETE FROM term_vectors WHERE key = ?", (old_key,)
                )
            adopted += 1
        if adopted:
            self.connection.commit()
        return adopted

    def _column_exists(self, name: str) -> bool:
        if self.connection is None:
            return False
        rows = self.connection.execute(
            "PRAGMA table_info(term_vectors)"
        ).fetchall()
        return any(row[1] == name for row in rows)

    def _fingerprint_filter(self) -> tuple[str, list[str]]:
        if self.model_fingerprint and self._has_fingerprint:
            return " AND fingerprint = ?", [self.model_fingerprint]
        return "", []

    def _key(self, norm: str) -> str:
        payload = self.model.encode("utf-8") + b"\0"
        if self.model_fingerprint:
            payload += self.model_fingerprint.encode("utf-8") + b"\0"
        payload += norm.encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def get_many(self, norms: Sequence[str]) -> dict[str, np.ndarray]:
        if self.connection is None or not norms:
            return {}
        wanted = list(dict.fromkeys(norms))
        keys = [self._key(norm) for norm in wanted]
        key_to_norm = dict(zip(keys, wanted, strict=True))
        found: dict[str, np.ndarray] = {}
        chunk_size = 400
        fp_sql, fp_params = self._fingerprint_filter()
        for start in range(0, len(keys), chunk_size):
            chunk = keys[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.connection.execute(
                f"SELECT key, vector FROM term_vectors "
                f"WHERE key IN ({placeholders}) AND model = ? AND dim = ?"
                f"{fp_sql}",
                (*chunk, self.model, self.dim, *fp_params),
            ).fetchall()
            for key, blob in rows:
                norm = key_to_norm.get(key)
                if norm is None:
                    continue
                arr = np.frombuffer(blob, dtype=np.float32)
                if arr.shape == (self.dim,):
                    found[norm] = arr
        return found

    def put_many(self, vectors: dict[str, np.ndarray]) -> None:
        if self.read_only:
            raise RuntimeError("cannot write to a read-only embedding cache")
        if self.connection is None:
            raise RuntimeError("embedding cache is not open")
        now = datetime.now(timezone.utc).isoformat()
        rows = []
        for norm, vector in vectors.items():
            arr = np.asarray(vector, dtype=np.float32)
            if arr.shape != (self.dim,):
                raise EmbeddingError(
                    f"cache vector for {norm!r} has shape {arr.shape}"
                )
            rows.append(
                (
                    self._key(norm),
                    norm,
                    self.model,
                    self.dim,
                    arr.tobytes(),
                    now,
                    self.model_fingerprint,
                )
            )
        self.connection.executemany(
            """
            INSERT INTO term_vectors(key, norm, model, dim, vector, updated_at, fingerprint)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
              norm = excluded.norm,
              model = excluded.model,
              dim = excluded.dim,
              vector = excluded.vector,
              updated_at = excluded.updated_at,
              fingerprint = excluded.fingerprint
            """,
            rows,
        )
        self.connection.commit()

    def count(self) -> int:
        if self.connection is None:
            return 0
        fp_sql, fp_params = self._fingerprint_filter()
        row = self.connection.execute(
            f"SELECT COUNT(*) FROM term_vectors WHERE model = ? AND dim = ?"
            f"{fp_sql}",
            (self.model, self.dim, *fp_params),
        ).fetchone()
        return int(row[0])

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def __enter__(self) -> "EmbeddingCache":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

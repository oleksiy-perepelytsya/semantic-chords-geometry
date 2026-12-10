"""Global writer coordinator, persistent graph state, and serving gate.

Implements the single-writer fence and serving barrier from plan §9.2 for the
current single-host deployment:

* A **non-expiring writer mutex** (``flock``) ensures at most one mutation
  process at a time.  Concurrent writers fail closed with ``build_busy``.
* A **serving gate** is a process-shared reader/writer lock.  Readers take a
  shared lease per request; the writer takes an exclusive lease, which drains
  in-flight readers and closes admission for the mutation's duration.
* A **persistent state document** in ``bary_meta`` records the run id, the
  state (``ready``/``building``/``unavailable``), and the generation counter.

The writer mutex and gate are re-entrant *within one process* so ``mm.update``
can hold them across stages while each stage entrypoint also requests them.
Separate processes always conflict.
"""

from __future__ import annotations

import fcntl
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, TextIO

from mm.db import BUILD_TIMEOUT_MS, connect

BUILD_ID = "build"

READY = "ready"
BUILDING = "building"
UNAVAILABLE = "unavailable"
RECOVERY = "recovery"


class WriterError(RuntimeError):
    """Base class for writer/gate failures with a stable machine code."""

    code = "writer_error"


class BuildBusyError(WriterError):
    code = "build_busy"


class BuildUnavailableError(WriterError):
    code = "build_unavailable"


class SchemaMismatchError(WriterError):
    code = "schema_mismatch"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_run_id() -> str:
    return uuid.uuid4().hex


def writer_lock_path(config: Any) -> Path:
    return config.embedding_cache_path.with_name("graph_writer.lock")


def gate_lock_path(config: Any) -> Path:
    return config.embedding_cache_path.with_name("graph_gate.lock")


# ---------------------------------------------------------------------------
# Persistent state
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GraphState:
    state: str
    run_id: str | None
    generation: int
    schema_version: str | None
    operation: str | None
    updated_at: Any = None
    ann_ready: bool = False
    error: str | None = None


def read_state(meta: Any) -> GraphState:
    """Read the persistent writer state, defaulting to ready on a fresh graph."""
    doc = meta.find_one({"_id": BUILD_ID}) or {}
    return GraphState(
        state=str(doc.get("write_state", READY)),
        run_id=doc.get("write_run_id"),
        generation=int(doc.get("generation", 0) or 0),
        schema_version=doc.get("schema_version"),
        operation=doc.get("write_operation"),
        updated_at=doc.get("write_updated_at"),
        ann_ready=bool(doc.get("ann_ready", False)),
        error=doc.get("write_error"),
    )


def assert_schema(
    config: Any, meta: Any, *, allow_migration: bool = False
) -> None:
    """Refuse to mutate a graph built under a different schema version.

    A missing build document is a fresh graph and is allowed.  ``--force`` must
    not bypass this; only an explicit migration path sets ``allow_migration``.
    """
    doc = meta.find_one({"_id": BUILD_ID}) or {}
    stored = doc.get("schema_version")
    if stored is None or stored == config.schema_version:
        return
    if allow_migration:
        return
    raise SchemaMismatchError(
        f"schema_mismatch: build document is {stored!r}, config is "
        f"{config.schema_version!r}; run the explicit migration instead of --force"
    )


class GraphStateStore:
    """Re-entrant state transaction for one writer process.

    ``begin`` moves the graph to ``building`` on the outermost entry and bumps
    the generation; ``ready``/``failed`` restore the terminal state on the
    outermost exit.  Nested entries (stages under ``mm.update``) are no-ops.
    """

    def __init__(self, config: Any, meta: Any) -> None:
        self.config = config
        self.meta = meta
        self._lock = threading.RLock()
        self._depth = 0
        self._run_id: str | None = None
        self._generation: int | None = None

    def begin(self, operation: str, *, run_id: str | None = None) -> str:
        with self._lock:
            if self._depth == 0:
                current = read_state(self.meta)
                self._generation = current.generation + 1
                self._run_id = run_id or new_run_id()
                now = _utcnow()
                self.meta.update_one(
                    {"_id": BUILD_ID},
                    {
                        "$set": {
                            "write_state": BUILDING,
                            "write_run_id": self._run_id,
                            "write_operation": operation,
                            "write_started_at": now,
                            "write_updated_at": now,
                            "write_error": None,
                            "generation": self._generation,
                        }
                    },
                    upsert=False,
                )
            self._depth += 1
            assert self._run_id is not None
            return self._run_id

    def ready(self) -> None:
        with self._lock:
            if self._depth == 0:
                return
            self._depth -= 1
            if self._depth != 0:
                return
            now = _utcnow()
            self.meta.update_one(
                {"_id": BUILD_ID},
                {
                    "$set": {
                        "write_state": READY,
                        "write_updated_at": now,
                        "write_finished_at": now,
                        "write_error": None,
                        "generation": self._generation,
                    }
                },
                upsert=False,
            )

    def failed(self, error: BaseException | str) -> None:
        with self._lock:
            self._depth = 0
            now = _utcnow()
            self.meta.update_one(
                {"_id": BUILD_ID},
                {
                    "$set": {
                        "write_state": UNAVAILABLE,
                        "write_updated_at": now,
                        "write_error": str(error)[:1000],
                    }
                },
                upsert=False,
            )


# ---------------------------------------------------------------------------
# OS locks (process-shared, re-entrant within one process)
# ---------------------------------------------------------------------------


def _open_lock(path: Path) -> TextIO:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("a+")


def _flock_writer(handle: TextIO, path: Path) -> None:
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise BuildBusyError(
            f"build_busy: another writer holds {path}"
        ) from exc


def _flock_gate(
    handle: TextIO, *, exclusive: bool, timeout: float
) -> None:
    if not exclusive:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BuildUnavailableError(
                "build_unavailable: maintenance in progress"
            ) from exc
        return

    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError as exc:
            if time.monotonic() >= deadline:
                raise BuildBusyError(
                    "build_busy: readers did not drain before the deadline"
                ) from exc
            time.sleep(0.05)


def _release(handle: TextIO) -> None:
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    handle.close()


class _Holder:
    __slots__ = ("writer", "gate", "depth", "run_id")

    def __init__(self, writer: TextIO, gate: TextIO, run_id: str) -> None:
        self.writer = writer
        self.gate = gate
        self.depth = 0
        self.run_id = run_id


_registry_lock = threading.Lock()
_holders: dict[str, _Holder] = {}


@contextmanager
def writer_session(
    config: Any,
    *,
    operation: str = "update",
    dry_run: bool = False,
    state_store: GraphStateStore | None = None,
    run_id: str | None = None,
    gate_timeout: float = 30.0,
    finalize: bool = True,
) -> Iterator[str | None]:
    """Hold the global writer mutex and exclusive serving lease.

    Re-entrant within one thread; a competing writer (another thread or a
    separate process) fails with ``build_busy``.  When ``state_store`` is
    supplied, the outermost entry moves the graph to ``building`` and sets it
    ``ready`` on success (unless ``finalize`` is False, which leaves it
    ``building`` for a resumable checkpoint) or ``unavailable`` on failure.
    """
    if dry_run:
        yield None
        return

    key = (str(writer_lock_path(config)), threading.get_ident())
    with _registry_lock:
        holder = _holders.get(key)
        outermost = holder is None
        if outermost:
            writer = _open_lock(writer_lock_path(config))
            try:
                _flock_writer(writer, writer_lock_path(config))
                gate = _open_lock(gate_lock_path(config))
                try:
                    _flock_gate(gate, exclusive=True, timeout=gate_timeout)
                except BaseException:
                    _release(writer)
                    raise
            except BaseException:
                if not writer.closed:
                    writer.close()
                raise
            holder = _Holder(writer, gate, run_id or new_run_id())
            _holders[key] = holder
        holder.depth += 1

    resolved_run = holder.run_id
    try:
        if outermost and state_store is not None:
            state_store.begin(operation, run_id=resolved_run)
        yield resolved_run
        if outermost and state_store is not None and finalize:
            state_store.ready()
    except BaseException as exc:
        if outermost and state_store is not None:
            state_store.failed(exc)
        raise
    finally:
        with _registry_lock:
            holder.depth -= 1
            if holder.depth == 0:
                _holders.pop(key, None)
                _release(holder.gate)
                _release(holder.writer)


class ServingGate:
    """Shared serving lease; refuses requests while maintenance holds it."""

    def __init__(self, config: Any, meta: Any | None = None) -> None:
        self.path = gate_lock_path(config)
        self.meta = meta

    @contextmanager
    def request(self) -> Iterator[None]:
        handle = _open_lock(self.path)
        try:
            _flock_gate(handle, exclusive=False, timeout=0.0)
            if self.meta is not None:
                state = read_state(self.meta)
                if state.state != READY:
                    raise BuildUnavailableError(
                        f"build_unavailable: graph state is {state.state!r}"
                    )
            yield
        finally:
            _release(handle)


@contextmanager
def graph_session(
    config: Any,
    *,
    operation: str,
    dry_run: bool = False,
    allow_migration: bool = False,
    finalize: bool = True,
) -> Iterator[GraphStateStore | None]:
    """Stage entrypoint session: schema guard + writer gate + persistent state.

    Standalone stage CLIs use this so they refuse a mismatched schema and share
    the global coordinator, rather than mutating the graph unprotected.
    """
    if dry_run:
        yield None
        return
    client = connect(config.mongo.uri, timeout_ms=BUILD_TIMEOUT_MS)
    try:
        meta = client[config.mongo.database][config.mongo.meta]
        assert_schema(config, meta, allow_migration=allow_migration)
        store = GraphStateStore(config, meta)
        with writer_session(
            config,
            operation=operation,
            state_store=store,
            finalize=finalize,
        ):
            yield store
    finally:
        client.close()
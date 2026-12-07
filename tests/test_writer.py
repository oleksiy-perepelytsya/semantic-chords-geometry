from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mm.writer import (
    BUILD_ID,
    BUILDING,
    READY,
    UNAVAILABLE,
    BuildBusyError,
    BuildUnavailableError,
    GraphStateStore,
    SchemaMismatchError,
    ServingGate,
    _flock_gate,
    _flock_writer,
    _open_lock,
    _release,
    assert_schema,
    read_state,
    writer_lock_path,
    writer_session,
)


class FakeMeta:
    def __init__(self, doc: dict | None = None) -> None:
        self.doc = dict(doc or {})
        self.updates: list[dict] = []

    def find_one(self, query, projection=None):  # noqa: ANN001
        if query.get("_id") == BUILD_ID:
            return dict(self.doc) if self.doc else None
        return None

    def update_one(self, query, update, upsert=False):  # noqa: ANN001
        self.updates.append(update)
        for key, value in update.get("$set", {}).items():
            self.doc[key] = value


def _config(tmp: Path):
    return SimpleNamespace(
        embedding_cache_path=tmp / "cache" / "term_embeddings.sqlite",
        schema_version="mm-v2",
    )


class WriterLockTests(unittest.TestCase):
    def test_second_writer_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.lock"
            first = _open_lock(path)
            try:
                _flock_writer(first, path)
                second = _open_lock(path)
                try:
                    with self.assertRaises(BuildBusyError) as ctx:
                        _flock_writer(second, path)
                    self.assertEqual(ctx.exception.code, "build_busy")
                finally:
                    second.close()
            finally:
                _release(first)

    def test_writer_session_is_reentrant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            with writer_session(config, operation="update") as outer:
                self.assertIsNotNone(outer)
                with writer_session(config, operation="s4") as inner:
                    self.assertEqual(inner, outer)
            # Released after the outermost exit; a fresh session succeeds.
            with writer_session(config, operation="update"):
                pass

    def test_writer_lock_path_under_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            self.assertEqual(
                writer_lock_path(config).name, "graph_writer.lock"
            )


class ServingGateTests(unittest.TestCase):
    def test_shared_leases_coexist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g.lock"
            one = _open_lock(path)
            two = _open_lock(path)
            try:
                _flock_gate(one, exclusive=False, timeout=0.0)
                _flock_gate(two, exclusive=False, timeout=0.0)
            finally:
                _release(one)
                _release(two)

    def test_exclusive_blocks_new_readers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g.lock"
            writer = _open_lock(path)
            reader = _open_lock(path)
            try:
                _flock_gate(writer, exclusive=True, timeout=0.0)
                with self.assertRaises(BuildUnavailableError) as ctx:
                    _flock_gate(reader, exclusive=False, timeout=0.0)
                self.assertEqual(ctx.exception.code, "build_unavailable")
            finally:
                _release(writer)
                _release(reader)

    def test_exclusive_times_out_when_reader_holds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g.lock"
            reader = _open_lock(path)
            writer = _open_lock(path)
            try:
                _flock_gate(reader, exclusive=False, timeout=0.0)
                with self.assertRaises(BuildBusyError):
                    _flock_gate(writer, exclusive=True, timeout=0.1)
            finally:
                _release(reader)
                _release(writer)

    def test_state_building_refuses_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            meta = FakeMeta({"write_state": BUILDING})
            with self.assertRaises(BuildUnavailableError):
                with ServingGate(config, meta).request():
                    pass

    def test_state_ready_admits_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            meta = FakeMeta({"write_state": READY})
            with ServingGate(config, meta).request():
                admitted = True
            self.assertTrue(admitted)


class GraphStateStoreTests(unittest.TestCase):
    def test_begin_and_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            meta = FakeMeta({"_id": BUILD_ID, "generation": 4, "write_state": READY})
            store = GraphStateStore(config, meta)
            run = store.begin("update")
            self.assertEqual(meta.doc["write_state"], BUILDING)
            self.assertEqual(meta.doc["generation"], 5)
            self.assertEqual(meta.doc["write_run_id"], run)
            store.ready()
            self.assertEqual(meta.doc["write_state"], READY)

    def test_failure_marks_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            meta = FakeMeta({"_id": BUILD_ID})
            store = GraphStateStore(config, meta)
            store.begin("update")
            store.failed(RuntimeError("boom"))
            self.assertEqual(meta.doc["write_state"], UNAVAILABLE)
            self.assertIn("boom", meta.doc["write_error"])

    def test_nested_begin_only_transitions_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            meta = FakeMeta({"_id": BUILD_ID, "generation": 0})
            store = GraphStateStore(config, meta)
            store.begin("update")
            store.begin("s4")
            store.ready()
            self.assertEqual(meta.doc["write_state"], BUILDING)
            store.ready()
            self.assertEqual(meta.doc["write_state"], READY)
            self.assertEqual(meta.doc["generation"], 1)

    def test_read_state_defaults_ready(self) -> None:
        state = read_state(FakeMeta())
        self.assertEqual(state.state, READY)
        self.assertEqual(state.generation, 0)


class SchemaGuardTests(unittest.TestCase):
    def test_fresh_graph_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            assert_schema(_config(Path(tmp)), FakeMeta())

    def test_matching_schema_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            assert_schema(
                _config(Path(tmp)),
                FakeMeta({"_id": BUILD_ID, "schema_version": "mm-v2"}),
            )

    def test_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SchemaMismatchError) as ctx:
                assert_schema(
                    _config(Path(tmp)),
                    FakeMeta({"_id": BUILD_ID, "schema_version": "flat-v1"}),
                )
            self.assertEqual(ctx.exception.code, "schema_mismatch")

    def test_explicit_migration_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            assert_schema(
                _config(Path(tmp)),
                FakeMeta({"_id": BUILD_ID, "schema_version": "flat-v1"}),
                allow_migration=True,
            )


class WriterSessionStateTests(unittest.TestCase):
    def test_session_drives_state_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            meta = FakeMeta({"_id": BUILD_ID, "generation": 0})
            store = GraphStateStore(config, meta)
            with writer_session(config, operation="update", state_store=store):
                self.assertEqual(meta.doc["write_state"], BUILDING)
            self.assertEqual(meta.doc["write_state"], READY)

    def test_session_failure_marks_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            meta = FakeMeta({"_id": BUILD_ID})
            store = GraphStateStore(config, meta)
            with self.assertRaises(RuntimeError):
                with writer_session(config, operation="update", state_store=store):
                    raise RuntimeError("boom")
            self.assertEqual(meta.doc["write_state"], UNAVAILABLE)


if __name__ == "__main__":
    unittest.main()
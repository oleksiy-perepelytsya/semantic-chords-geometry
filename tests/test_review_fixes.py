from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from mm.config import load_config
from mm.migrate_v2 import run_migration
from mm.relations import exact_rank_geometric, parents
from mm.similarity import (
    COMPATIBLE,
    DictReader,
    EXACT_STATE,
    RelationRef,
    RelationScorer,
    SKETCH_COSINE,
)
from mm.writer import BuildBusyError, writer_session


class _Cursor(list):
    def limit(self, n):
        return self


class _Nodes:
    def __init__(self, docs):
        self.docs = docs

    def find(self, query, projection=None):
        out = []
        for doc in self.docs:
            if all(doc.get(k) == v for k, v in query.items()):
                out.append({k: doc[k] for k in (projection or doc) if k in doc})
        return _Cursor(out)

    def find_one(self, query, projection=None):
        for doc in self.docs:
            if all(doc.get(k) == v for k, v in query.items()):
                return dict(doc)
        return None


class ParentsFidelityTests(unittest.TestCase):
    def test_every_role_occurrence_is_retained(self) -> None:
        nodes = _Nodes(
            [
                {
                    "_id": "M",
                    "node_type": "meta_chord",
                    "cm1": "X",
                    "bridge": "X",
                    "cm2": "Y",
                    "depth": 1,
                    "level": 12,
                    "tension": {"cm1": "+", "cm2": "+"},
                }
            ]
        )
        found = parents(nodes, "X")
        roles = sorted(item["role"] for item in found)
        self.assertEqual(roles, ["bridge", "cm1"])


class FakeReader:
    """Reader that forbids CM lookups on relation ids (meta children)."""

    def __init__(self, nodes, cm, sketches):
        self.nodes = nodes
        self._cm = cm
        self._sk = sketches
        self.cm_calls: list[tuple[str, str]] = []

    def get_node(self, relation_id):
        return self.nodes.get(relation_id)

    def cm_cosine(self, x, y):
        if x in self.nodes or y in self.nodes:
            raise AssertionError("cm_cosine called on a relation id")
        self.cm_calls.append((x, y))
        if x == y:
            return 1.0
        return float(self._cm.get((x, y), self._cm.get((y, x), 0.0)))

    def preload_cms(self, ids):  # noqa: ANN001
        return None

    def preload_sketches(self, ids, field):  # noqa: ANN001
        return None

    def unit(self, rel_id, field):
        return self._sk.get((rel_id, field))


class CompatibleRecursionTests(unittest.TestCase):
    def test_zero_child_contributes_zero_not_ineligible(self) -> None:
        plus = {"cm1": "+", "cm2": "+"}
        minus = {"cm1": "-", "cm2": "+"}
        a = RelationRef("chord", "a1", "a2", "a3", "base", tension=plus, id="a")
        b = RelationRef("chord", "b1", "b2", "b3", "base", tension=minus, id="b")
        p = RelationRef("meta_chord", "a", "a", "a", "meta", tension=plus, id="p")
        q = RelationRef("meta_chord", "b", "a", "a", "meta", tension=plus, id="q")
        reader = DictReader(
            {"a": a, "b": b, "p": p, "q": q},
            cm_cosines={("a1", "b1"): 1.0, ("a2", "b2"): 1.0, ("a3", "b3"): 1.0},
        )
        result = RelationScorer(reader, tension_mode=COMPATIBLE).score(p, q)
        self.assertTrue(result.eligible)
        self.assertAlmostEqual(result.score, 0.75, places=6)


class GeometricExactStateTests(unittest.TestCase):
    def _query_and_candidate(self, candidate_tension):
        plus = {"cm1": "+", "cm2": "+"}
        query = RelationRef("chord", "q1", "q2", "q3", "base", tension=plus, id="q")
        doc = {
            "_id": "c",
            "node_type": "chord",
            "cm1": "c1",
            "bridge": "c2",
            "cm2": "c3",
            "shape_id": "base",
            "tension": candidate_tension,
        }
        sketches = {("c", "sketch"): np.array([1.0, 0.0], dtype=np.float32)}
        reader = FakeReader({}, {}, sketches)
        units = {"sketch": np.array([1.0, 0.0], dtype=np.float32)}
        return reader, query, units, [doc]

    def test_exact_state_filters_opposite_tension(self) -> None:
        reader, query, units, docs = self._query_and_candidate(
            {"cm1": "-", "cm2": "+"}
        )
        ranked, _ = exact_rank_geometric(
            reader, query, units, docs, score_mode=SKETCH_COSINE, tension_mode=EXACT_STATE
        )
        self.assertEqual(ranked, [])

    def test_nonpositive_is_returned(self) -> None:
        reader, query, units, docs = self._query_and_candidate(
            {"cm1": "+", "cm2": "+"}
        )
        reader._sk[("c", "sketch")] = np.array([-1.0, 0.0], dtype=np.float32)
        ranked, _ = exact_rank_geometric(
            reader, query, units, docs, score_mode=SKETCH_COSINE, tension_mode=EXACT_STATE
        )
        self.assertEqual(len(ranked), 1)
        self.assertLess(ranked[0]["score"], 0.0)


class WriterThreadTests(unittest.TestCase):
    def test_competing_thread_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = SimpleNamespace(
                embedding_cache_path=Path(tmp) / "cache" / "term_embeddings.sqlite"
            )
            import threading

            error: list[Exception] = []

            def competing() -> None:
                try:
                    with writer_session(config, operation="update"):
                        pass
                except Exception as exc:  # noqa: BLE001
                    error.append(exc)

            with writer_session(config, operation="update"):
                thread = threading.Thread(target=competing)
                thread.start()
                thread.join()
            self.assertTrue(error)
            self.assertIsInstance(error[0], BuildBusyError)


class MigrationReadinessTests(unittest.TestCase):
    def test_partial_migration_does_not_activate(self) -> None:
        class Meta:
            def __init__(self):
                self.doc = {
                    "_id": "build",
                    "schema_version": "flat-v1",
                    "write_state": "ready",
                    "generation": 0,
                }

            def find_one(self, *args):
                return dict(self.doc)

            def update_one(self, query, update, **kwargs):
                self.doc.update(update.get("$set", {}))

        meta = Meta()
        config = load_config("config/mm-v2.json")
        client = MagicMock()
        client.__getitem__.return_value.__getitem__.side_effect = (
            lambda name: meta if name == config.mongo.meta else MagicMock()
        )
        with (
            patch("mm.migrate_v2.connect", return_value=client),
            patch(
                "mm.migrate_v2.resolve_geometry_context",
                return_value={
                    "geometry_id": "g",
                    "mu_sha": "mu",
                    "model_fingerprint": "fp",
                },
            ),
            patch("mm.migrate_v2._set_geometry_fields", return_value={"updated": 3}),
            patch(
                "mm.migrate_v2._backfill_chords",
                return_value={"processed": 1, "written": 1},
            ),
        ):
            result = run_migration(config, apply=True, limit=1)
        self.assertFalse(result["complete"])
        # Schema must not flip and the graph must not be marked ready.
        self.assertEqual(meta.doc["schema_version"], "flat-v1")
        self.assertEqual(meta.doc["write_state"], "building")


if __name__ == "__main__":
    unittest.main()
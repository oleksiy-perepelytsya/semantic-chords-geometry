from __future__ import annotations

import unittest
from types import SimpleNamespace

from mm.relations import hybrid_candidate_ids
from mm.similarity import RelationRef


class FakeNodes:
    def __init__(self, docs: list[dict]) -> None:
        self.docs = docs

    def find(self, query, projection=None):  # noqa: ANN001
        out = []
        for doc in self.docs:
            if self._match(doc, query):
                out.append({k: doc[k] for k in (projection or doc) if k in doc})
        return iter(out)

    @staticmethod
    def _match(doc: dict, query: dict) -> bool:
        for key, value in query.items():
            if isinstance(value, dict) and "$in" in value:
                if doc.get(key) not in value["$in"]:
                    return False
            elif doc.get(key) != value:
                return False
        return True

    def aggregate(self, pipeline):  # pragma: no cover - overridden in tests
        return iter([])


class FakeReader:
    def __init__(self, cms):
        self._cms = cms

    def cm_map(self):
        return self._cms

    def get_node(self, relation_id):
        return None

    def unit(self, rel_id, field):
        return None


def _config(**overrides):
    base = {
        "sketch_candidates": 200,
        "tension_sketch_candidates": 200,
        "cm_candidates_per_role": 40,
        "child_candidates_per_role": 20,
        "candidate_id_cap": 50_000,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class HybridCandidateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.qref = RelationRef(
            node_type="chord",
            cm1="C1",
            bridge="C2",
            cm2="C3",
            shape_id="base",
            tension={"cm1": "+", "cm2": "+"},
        )
        self.nodes = FakeNodes(
            [
                {"_id": "A", "node_type": "chord", "cm1": "C1"},
                {"_id": "B", "node_type": "chord", "cm1": "CX"},
                {"_id": "C", "node_type": "chord", "bridge": "C2"},
                {"_id": "D", "node_type": "chord", "cm2": "C3"},
            ]
        )
        self.reader = FakeReader({"C1": object(), "C2": object(), "C3": object()})

        def ann(index, path, vector, k, filt):  # noqa: ANN001
            if path == "sketch":
                return ["A", "B"]
            if path == "sketch_tension":
                return ["C"]
            if path == "vector":
                return ["C1"]
            return []

        self.ann = ann

    def test_union_covers_all_sources(self) -> None:
        result = hybrid_candidate_ids(
            _config(),
            self.nodes,
            self.reader,
            self.qref,
            "gid",
            query_sketch=object(),
            query_tension_sketch=object(),
            tension_specified=True,
            ann_search=self.ann,
        )
        self.assertEqual(set(result["ids"]), {"A", "B", "C", "D"})
        self.assertIn("sketch_ann", result["sources"])
        self.assertIn("tension_ann", result["sources"])
        self.assertIn("role_exact", result["sources"])
        self.assertIn("cm_neighbour_expand", result["sources"])
        self.assertFalse(result["truncated"])

    def test_ignore_mode_skips_tension_channel(self) -> None:
        result = hybrid_candidate_ids(
            _config(),
            self.nodes,
            self.reader,
            self.qref,
            "gid",
            query_sketch=object(),
            query_tension_sketch=object(),
            tension_specified=True,
            include_tension_channel=False,
            ann_search=self.ann,
        )
        self.assertNotIn("tension_ann", result["sources"])

    def test_cap_marks_truncation(self) -> None:
        result = hybrid_candidate_ids(
            _config(candidate_id_cap=2),
            self.nodes,
            self.reader,
            self.qref,
            "gid",
            query_sketch=object(),
            ann_search=self.ann,
        )
        self.assertTrue(result["truncated"])
        self.assertEqual(result["union_before_cap"], 4)
        self.assertEqual(result["total"], 2)


if __name__ == "__main__":
    unittest.main()
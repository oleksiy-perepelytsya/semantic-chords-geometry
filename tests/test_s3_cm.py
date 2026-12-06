from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mm.ids import cm_id, term_id
from mm.ingest import scan_source
from mm.s3_cm import centroid, cm_document, collect_cms
from mm.vectors import VECTOR_SUBTYPE, l2_normalise, unpack_vec


def make_row(roles: tuple[list[str], list[str], list[str]]) -> str:
    cm1, bridge, cm2 = roles
    return json.dumps(
        {
            "cm1_terms": cm1,
            "bridge_terms": bridge,
            "cm2_terms": cm2,
            "tension": {"cm1": None, "cm2": None},
            "source_mb_id": "mb",
            "source_level": 12,
            "author": "test",
            "rationale": "test",
            "grounding_probes": [],
        }
    )


class S3CollectTests(unittest.TestCase):
    def test_collect_deduplicates_across_rows_and_roles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.jsonl"
            path.write_text(
                make_row((["B", "a"], ["c", "d"], ["e", "f"])) + "\n"
                + make_row((["a", "b"], ["d", "c"], ["g", "f"])) + "\n",
                encoding="utf-8",
            )
            cms = collect_cms(scan_source(path))
            expected = {
                ("a", "b"),
                ("c", "d"),
                ("e", "f"),
                ("f", "g"),
            }
            self.assertEqual(set(cms.values()), expected)
            self.assertEqual(len(cms), 4)
            for key in cms.values():
                self.assertEqual(list(key), sorted(key))

    def test_cm_id_is_insensitive_to_source_order(self) -> None:
        self.assertEqual(cm_id(["b", "a", "c"]), cm_id(["c", "a", "b"]))
        self.assertNotEqual(cm_id(["a", "b"]), cm_id(["a", "c"]))


class S3VectorTests(unittest.TestCase):
    def test_centroid_is_unit_and_order_independent(self) -> None:
        v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        forward = centroid([v1, v2])
        reverse = centroid([v2, v1])
        np.testing.assert_allclose(forward, reverse, rtol=0, atol=1e-7)
        self.assertAlmostEqual(float(np.linalg.norm(forward)), 1.0, places=6)
        np.testing.assert_allclose(
            forward, l2_normalise(np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32))
        )

    def test_single_vector_centroid_is_itself(self) -> None:
        vector = l2_normalise(np.arange(1, 9, dtype=np.float32))
        np.testing.assert_allclose(centroid([vector]), vector, rtol=0, atol=1e-7)

    def test_cm_document_shape(self) -> None:
        norm_terms = ["b", "a"]
        ids = [term_id(term) for term in norm_terms]
        vector = l2_normalise(np.arange(1, 5, dtype=np.float32))
        doc = cm_document(cm_id(norm_terms), ids, vector)
        self.assertEqual(
            set(doc), {"_id", "node_type", "level", "ns", "terms", "vector"}
        )
        self.assertEqual(doc["node_type"], "cm")
        self.assertEqual(doc["level"], 14)
        self.assertEqual(doc["ns"], "authored")
        self.assertEqual(doc["terms"], sorted(ids))
        self.assertEqual(doc["vector"].subtype, VECTOR_SUBTYPE)
        np.testing.assert_allclose(unpack_vec(doc["vector"], 4), vector, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

import numpy as np

from mm.search import (
    MAX_CHORD_TERMS_PER_ROLE,
    attestation_view,
    center_query,
    compose_chord_sketch,
    rank_chord_candidates,
    validate_chord_request,
    validate_random_request,
    validate_search_request,
)
from mm.sketch import Sketch3
from mm.vectors import l2_normalise


class SearchArgumentTests(unittest.TestCase):
    def test_validate_clamps_and_strips(self) -> None:
        query, doc_type, top_k, max_context = validate_search_request(
            "  ash incineration  ", "any", 99, 99
        )
        self.assertEqual(query, "ash incineration")
        self.assertEqual(doc_type, "any")
        self.assertEqual(top_k, 20)
        self.assertEqual(max_context, 20)

    def test_validate_rejects_empty_query_and_bad_type(self) -> None:
        with self.assertRaises(ValueError):
            validate_search_request("   ")
        with self.assertRaises(ValueError):
            validate_search_request("ash", "node")


class CenteredQueryTests(unittest.TestCase):
    def test_center_query_is_unit_norm(self) -> None:
        raw = l2_normalise(np.arange(1, 9, dtype=np.float32))
        mu = np.linspace(-0.1, 0.1, 8, dtype=np.float32)
        centered = center_query(raw, mu)
        self.assertEqual(centered.shape, (8,))
        self.assertAlmostEqual(float(np.linalg.norm(centered)), 1.0, places=6)
        expected = l2_normalise(raw - mu)
        np.testing.assert_allclose(centered, expected, rtol=0, atol=1e-6)

    def test_center_query_rejects_shape_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            center_query(np.ones(4, dtype=np.float32), np.ones(5, dtype=np.float32))

    def test_center_query_rejects_non_finite(self) -> None:
        with self.assertRaises(ValueError):
            center_query(
                np.array([1.0, np.nan], dtype=np.float32),
                np.zeros(2, dtype=np.float32),
            )


class ChordRankingTests(unittest.TestCase):
    def test_ranks_by_best_matching_role_and_reports_all_matches(self) -> None:
        chords = [
            {
                "_id": "chord-low",
                "cm1": "cm-a",
                "bridge": "cm-b",
                "cm2": "cm-c",
            },
            {
                "_id": "chord-high",
                "cm1": "cm-x",
                "bridge": "cm-y",
                "cm2": "cm-z",
            },
            {
                "_id": "chord-none",
                "cm1": "cm-p",
                "bridge": "cm-q",
                "cm2": "cm-r",
            },
        ]
        scores = {
            "cm-a": 0.40,
            "cm-b": 0.50,
            "cm-c": 0.45,
            "cm-x": 0.70,
            "cm-y": 0.60,
            "cm-z": 0.55,
        }
        ranked = rank_chord_candidates(chords, scores)
        self.assertEqual([item["chord"]["_id"] for item in ranked],
                         ["chord-high", "chord-low"])
        self.assertEqual(ranked[0]["score"], 0.70)
        self.assertEqual(
            set(ranked[0]["matched_cms"]), {"cm1", "bridge", "cm2"}
        )
        self.assertEqual(ranked[1]["score"], 0.50)


class ChordRequestTests(unittest.TestCase):
    def test_normalises_dedupes_and_sorts_each_role(self) -> None:
        cm1, bridge, cm2, top_k = validate_chord_request(
            ["  Ash ", "ash", "Incineration"],
            "Incinerate",
            ["Cinefaction", "cinefaction"],
            3,
        )
        self.assertEqual(cm1, ["ash", "incineration"])
        self.assertEqual(bridge, ["incinerate"])
        self.assertEqual(cm2, ["cinefaction"])
        self.assertEqual(top_k, 3)

    def test_accepts_a_bare_string_as_a_single_term_role(self) -> None:
        cm1, bridge, cm2, top_k = validate_chord_request("ash", "fire", "dust")
        self.assertEqual((cm1, bridge, cm2), (["ash"], ["fire"], ["dust"]))
        self.assertEqual(top_k, 5)

    def test_clamps_top_k(self) -> None:
        self.assertEqual(validate_chord_request("a", "b", "c", 99)[3], 20)
        self.assertEqual(validate_chord_request("a", "b", "c", 0)[3], 1)

    def test_rejects_empty_role_and_blank_term(self) -> None:
        with self.assertRaises(ValueError):
            validate_chord_request([], "b", "c")
        with self.assertRaises(ValueError):
            validate_chord_request("   ", "b", "c")

    def test_rejects_bad_types_and_oversized_roles(self) -> None:
        with self.assertRaises(ValueError):
            validate_chord_request([1, 2], "b", "c")
        with self.assertRaises(ValueError):
            validate_chord_request({"ash"}, "b", "c")
        with self.assertRaises(ValueError):
            validate_chord_request(
                [f"term {i}" for i in range(MAX_CHORD_TERMS_PER_ROLE + 1)],
                "b",
                "c",
            )


class ComposeChordSketchTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        self.cm1 = l2_normalise(rng.standard_normal(8).astype(np.float32))
        self.bridge = l2_normalise(rng.standard_normal(8).astype(np.float32))
        self.cm2 = l2_normalise(rng.standard_normal(8).astype(np.float32))
        self.kwargs = {"dim": 8, "m": 64, "seeds": [17, 29, 43]}

    def test_matches_the_s4_composition_and_is_unit_norm(self) -> None:
        sketch = compose_chord_sketch(
            self.cm1, self.bridge, self.cm2, **self.kwargs
        )
        expected = l2_normalise(
            Sketch3(8, 64, [17, 29, 43])(self.cm1, self.bridge, self.cm2)
        )
        self.assertEqual(sketch.shape, (64,))
        self.assertAlmostEqual(float(np.linalg.norm(sketch)), 1.0, places=6)
        np.testing.assert_allclose(sketch, expected, rtol=0, atol=1e-6)

    def test_is_deterministic(self) -> None:
        first = compose_chord_sketch(
            self.cm1, self.bridge, self.cm2, **self.kwargs
        )
        second = compose_chord_sketch(
            self.cm1, self.bridge, self.cm2, **self.kwargs
        )
        np.testing.assert_array_equal(first, second)

    def test_rejects_wrong_shape_and_non_finite(self) -> None:
        with self.assertRaises(ValueError):
            compose_chord_sketch(np.ones(7, np.float32), self.bridge, self.cm2,
                                 **self.kwargs)
        with self.assertRaises(ValueError):
            compose_chord_sketch(
                np.array([np.nan] * 8, np.float32), self.bridge, self.cm2,
                **self.kwargs
            )


class RandomRequestTests(unittest.TestCase):
    def test_clamps_and_defaults(self) -> None:
        self.assertEqual(validate_random_request(), (1, 3, 1))
        self.assertEqual(validate_random_request(99, 99, -5), (10, 10, 0))
        self.assertEqual(validate_random_request(0, 0, 2), (1, 1, 2))

    def test_rejects_non_integer(self) -> None:
        with self.assertRaises(ValueError):
            validate_random_request("x")  # type: ignore[arg-type]


class AttestationViewTests(unittest.TestCase):
    def test_attestation_view_keeps_payload_not_internal_fields(self) -> None:
        doc = {
            "_id": "sha256:att",
            "chord": "sha256:chord",
            "file_sha": "abc",
            "source_line": 2152,
            "source_mb_id": "mb",
            "source_level": 12,
            "tension_status": "explicit",
            "author": "model",
            "rationale": "because",
            "grounding_probes": ["probe"],
            "independence": {"class": "unknown", "basis": "unknown"},
        }
        view = attestation_view(doc)
        self.assertNotIn("file_sha", view)
        self.assertNotIn("chord", view)
        self.assertEqual(view["id"], "sha256:att")
        self.assertEqual(view["source_line"], 2152)
        self.assertEqual(view["grounding_probes"], ["probe"])


if __name__ == "__main__":
    unittest.main()

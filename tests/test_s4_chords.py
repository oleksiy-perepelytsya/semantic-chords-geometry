from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mm.ids import chord_id, cm_id
from mm.ingest import NormalizedRow, scan_source
from mm.s4_chords import (
    AttestationSpec,
    ChordSpec,
    attestation_document,
    chord_document,
    collect_chords,
    theory_of_mind_by_chord,
)
from mm.sketch import CountSketch, Sketch3
from mm.vectors import VECTOR_SUBTYPE, l2_normalise, unpack_vec


def make_row(
    roles: tuple[list[str], list[str], list[str]],
    tension: dict[str, str | None] | None = None,
    *,
    author: str | None = "author",
    rationale: str | None = "reason",
    probes: list[str] | None = None,
    theory_of_mind: str | None = None,
) -> str:
    cm1, bridge, cm2 = roles
    payload = {
        "cm1_terms": cm1,
        "bridge_terms": bridge,
        "cm2_terms": cm2,
        "source_mb_id": "mb",
        "source_level": 12,
        "author": author,
        "rationale": rationale,
        "grounding_probes": probes or [],
    }
    if tension is not None:
        payload["tension"] = tension
    if theory_of_mind is not None:
        payload["theory_of_mind"] = theory_of_mind
    return json.dumps(payload)


class S4CollectTests(unittest.TestCase):
    def _scan(self, rows: list[str]):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "source.jsonl"
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return scan_source(path)

    def test_collect_dedups_chords_and_keeps_one_attestation_per_row(self) -> None:
        scan = self._scan(
            [
                make_row(
                    (["a", "b"], ["c"], ["d"]), {"cm1": "+", "cm2": "+"}
                ),
                make_row(
                    (["b", "a"], ["c"], ["d"]), {"cm1": "+", "cm2": "+"}
                ),
                make_row(
                    (["a", "b"], ["c"], ["d"]), {"cm1": "-", "cm2": "+"}
                ),
                make_row(
                    (["a", "b"], ["c"], ["e"]), {"cm1": "+", "cm2": "+"}
                ),
            ]
        )
        chords, attestations, structures = collect_chords(scan)
        self.assertEqual(len(chords), 3)
        self.assertEqual(len(attestations), 4)
        self.assertEqual(structures, 2)
        self.assertEqual(len({spec.att_id for spec in attestations}), 4)
        for spec in attestations:
            self.assertIn(spec.chord, chords)

    def test_collect_preserves_tension_and_backfill(self) -> None:
        scan = self._scan(
            [
                make_row((["a"], ["b"], ["c"]), {"cm1": "+", "cm2": None}),
                make_row((["a"], ["b"], ["c"])),
            ]
        )
        chords, attestations, structures = collect_chords(scan)
        self.assertEqual(len(chords), 2)
        self.assertEqual(len(attestations), 2)
        self.assertEqual(structures, 1)
        statuses = {spec.row.tension_status for spec in attestations}
        self.assertEqual(statuses, {"explicit", "missing_backfilled"})
        tensions = {json.dumps(spec.tension, sort_keys=True) for spec in chords.values()}
        self.assertIn(json.dumps({"cm1": "+", "cm2": None}), tensions)
        self.assertIn(json.dumps({"cm1": None, "cm2": None}), tensions)

    def test_chord_id_is_tension_and_role_order_sensitive(self) -> None:
        cm1 = cm_id(["a"])
        bridge = cm_id(["b"])
        cm2 = cm_id(["c"])
        plus_plus = chord_id(cm1, bridge, cm2, {"cm1": "+", "cm2": "+"})
        minus_plus = chord_id(cm1, bridge, cm2, {"cm1": "-", "cm2": "+"})
        swapped = chord_id(cm2, bridge, cm1, {"cm1": "+", "cm2": "+"})
        self.assertNotEqual(plus_plus, minus_plus)
        self.assertNotEqual(plus_plus, swapped)


class TheoryOfMindTests(unittest.TestCase):
    def test_aggregates_distinct_entities_and_ignores_self_thought(self) -> None:
        scan = scan_source(
            self._write(
                [
                    make_row((["a"], ["b"], ["c"]), theory_of_mind="Alice"),
                    make_row((["a"], ["b"], ["c"]), theory_of_mind="gpt-6"),
                    make_row((["a"], ["b"], ["c"]), theory_of_mind="Alice"),
                    make_row((["a"], ["b"], ["c"])),
                ]
            )
        )
        chords, attestations, _ = collect_chords(scan)
        by_chord = theory_of_mind_by_chord(attestations)
        self.assertEqual(len(chords), 1)
        chord = next(iter(chords))
        self.assertEqual(by_chord[chord], ("Alice", "gpt-6"))

    def test_absent_entity_leaves_chord_with_empty_list(self) -> None:
        scan = scan_source(
            self._write([make_row((["a"], ["b"], ["c"]))])
        )
        chords, attestations, _ = collect_chords(scan)
        self.assertEqual(theory_of_mind_by_chord(attestations), {})
        spec = next(iter(chords.values()))
        doc = chord_document(next(iter(chords)), spec, np.ones(4, np.float32))
        self.assertEqual(doc["theory_of_mind"], [])

    def _write(self, rows: list[str]):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "source.jsonl"
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return path


class S4DocumentTests(unittest.TestCase):
    def test_chord_document_shape(self) -> None:
        spec = ChordSpec("cm1", "bridge", "cm2", {"cm1": "+", "cm2": None})
        sketch = l2_normalise(np.arange(1, 17, dtype=np.float32))
        doc = chord_document(chord_id("cm1", "bridge", "cm2", spec.tension), spec, sketch)
        self.assertEqual(
            set(doc),
            {
                "_id",
                "node_type",
                "level",
                "cm1",
                "bridge",
                "cm2",
                "tension",
                "theory_of_mind",
                "sketch",
            },
        )
        self.assertEqual(doc["node_type"], "chord")
        self.assertEqual(doc["level"], 13)
        self.assertNotIn("n_attest", doc)
        self.assertNotIn("terms", doc)
        self.assertEqual(doc["tension"], {"cm1": "+", "cm2": None})
        self.assertEqual(doc["sketch"].subtype, VECTOR_SUBTYPE)
        np.testing.assert_allclose(unpack_vec(doc["sketch"], 16), sketch, rtol=1e-6)

    def test_attestation_document_shape_and_payload(self) -> None:
        row = NormalizedRow(
            source_line=7,
            cm1_terms=("a",),
            bridge_terms=("b",),
            cm2_terms=("c",),
            tension={"cm1": "+", "cm2": None},
            tension_status="explicit",
            source_mb_id="mb",
            source_level=12,
            author="author",
            rationale="reason",
            grounding_probes=("probe",),
        )
        spec = AttestationSpec("att", "chord", row)
        doc = attestation_document(spec, "sha256:file")
        self.assertEqual(
            set(doc),
            {
                "_id",
                "object_id",
                "object_type",
                "chord",
                "file_sha",
                "source_line",
                "source_mb_id",
                "source_level",
                "tension_status",
                "author",
                "rationale",
                "grounding_probes",
                "theory_of_mind",
                "independence",
            },
        )
        self.assertNotIn("node_type", doc)
        self.assertNotIn("tension", doc)
        self.assertNotIn("cm1", doc)
        self.assertEqual(doc["chord"], "chord")
        self.assertEqual(doc["file_sha"], "sha256:file")
        self.assertEqual(doc["source_line"], 7)
        self.assertEqual(doc["grounding_probes"], ["probe"])
        self.assertEqual(
            doc["independence"], {"class": "unknown", "basis": "unknown"}
        )


class CountSketchTests(unittest.TestCase):
    def test_count_sketch_is_deterministic_and_linear(self) -> None:
        a = CountSketch(16, 64, 17)
        b = CountSketch(16, 64, 17)
        np.testing.assert_array_equal(a.h, b.h)
        np.testing.assert_array_equal(a.s, b.s)

        x = np.arange(1, 17, dtype=np.float32)
        np.testing.assert_array_equal(a(x), b(x))
        np.testing.assert_allclose(a(2.0 * x), 2.0 * a(x), rtol=1e-6, atol=1e-6)
        self.assertEqual(a(x).shape, (64,))
        self.assertEqual(a(np.stack([x, x])).shape, (2, 64))


class Sketch3Tests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.a = l2_normalise(rng.normal(size=32).astype(np.float32))
        self.b = l2_normalise(rng.normal(size=32).astype(np.float32))
        self.c = l2_normalise(rng.normal(size=32).astype(np.float32))
        self.sketch = Sketch3(32, 128, [17, 29, 43])

    def test_shape_and_determinism(self) -> None:
        first = self.sketch(self.a, self.b, self.c)
        second = Sketch3(32, 128, [17, 29, 43])(self.a, self.b, self.c)
        self.assertEqual(first.shape, (128,))
        np.testing.assert_array_equal(first, second)

    def test_unit_norm_after_normalisation(self) -> None:
        vector = l2_normalise(self.sketch(self.a, self.b, self.c))
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=6)

    def test_is_order_sensitive(self) -> None:
        forward = l2_normalise(self.sketch(self.a, self.b, self.c))
        swapped = l2_normalise(self.sketch(self.c, self.b, self.a))
        self.assertGreater(float(np.max(np.abs(forward - swapped))), 1e-3)
        self.assertLess(float(np.dot(forward, swapped)), 0.999)

    def test_is_trilinear(self) -> None:
        base = self.sketch(self.a, self.b, self.c)
        scaled = self.sketch(2.0 * self.a, self.b, self.c)
        np.testing.assert_allclose(scaled, 2.0 * base, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()

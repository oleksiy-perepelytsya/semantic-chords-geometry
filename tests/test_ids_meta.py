from __future__ import annotations

import unittest

from mm.ids import (
    base_shape_id,
    chord_id,
    cm_id,
    meta_attestation_id,
    meta_chord_id,
    meta_shape_id,
)

# Values that must stay pinned: identity recipe conformance (plan §4.2, §8.4).
CYCLE_210_CM1 = (
    "sha256:15bc9ee62f199e5641ad8083227c31a916da344a033899ba5a845a379564e07f"
)
CYCLE_210_BRIDGE = (
    "sha256:866924a09d5f44898fff2e5c42acbe8c421aa601e563cda9e8fc9d751a564eea"
)
CYCLE_210_CM2 = (
    "sha256:b62623ebb37b83b7a2a99fd21a5c13353f1c522f2c36868d47955d3c40a81335"
)
CYCLE_210_META_ID = (
    "sha256:9458375bd11e140d47f68238ecae677e6906e8124ce3be2badc90ff1cf85f85c"
)
BASE_SHAPE = (
    "sha256:7484fa0c1bccdd67c925a28d8c863744bf7b524021d5f83f64c802453d757387"
)
TENSION_STATES = ["+", "-", None]


class BaseShapeTests(unittest.TestCase):
    def test_base_shape_matches_fixture(self) -> None:
        self.assertEqual(base_shape_id(), BASE_SHAPE)

    def test_base_shape_is_stable(self) -> None:
        self.assertEqual(base_shape_id(), base_shape_id())


class MetaIdTests(unittest.TestCase):
    def test_cycle_210_matches_fixture(self) -> None:
        meta = meta_chord_id(
            CYCLE_210_CM1,
            CYCLE_210_BRIDGE,
            CYCLE_210_CM2,
            {"cm1": "+", "cm2": "+"},
        )
        self.assertEqual(meta, CYCLE_210_META_ID)

    def test_all_nine_parent_states_are_distinct(self) -> None:
        ids = {
            meta_chord_id(
                CYCLE_210_CM1,
                CYCLE_210_BRIDGE,
                CYCLE_210_CM2,
                {"cm1": t1, "cm2": t2},
            )
            for t1 in TENSION_STATES
            for t2 in TENSION_STATES
        }
        self.assertEqual(len(ids), 9)

    def test_null_is_not_plus(self) -> None:
        null_id = meta_chord_id(
            CYCLE_210_CM1,
            CYCLE_210_BRIDGE,
            CYCLE_210_CM2,
            {"cm1": None, "cm2": None},
        )
        plus_id = meta_chord_id(
            CYCLE_210_CM1,
            CYCLE_210_BRIDGE,
            CYCLE_210_CM2,
            {"cm1": "+", "cm2": "+"},
        )
        self.assertNotEqual(null_id, plus_id)

    def test_role_order_is_part_of_identity(self) -> None:
        forward = meta_chord_id(
            CYCLE_210_CM1, CYCLE_210_BRIDGE, CYCLE_210_CM2, {"cm1": "+", "cm2": "+"}
        )
        swapped = meta_chord_id(
            CYCLE_210_CM2, CYCLE_210_BRIDGE, CYCLE_210_CM1, {"cm1": "+", "cm2": "+"}
        )
        self.assertNotEqual(forward, swapped)


class MetaShapeTests(unittest.TestCase):
    def test_requires_three_children(self) -> None:
        with self.assertRaises(ValueError):
            meta_shape_id(["a", "b"])

    def test_order_sensitive_and_stable(self) -> None:
        a, b, c = "sha256:aaa", "sha256:bbb", "sha256:ccc"
        first = meta_shape_id([a, b, c])
        self.assertEqual(first, meta_shape_id([a, b, c]))
        self.assertNotEqual(first, meta_shape_id([c, b, a]))

    def test_differs_from_base_shape(self) -> None:
        shape = meta_shape_id([BASE_SHAPE, BASE_SHAPE, BASE_SHAPE])
        self.assertNotEqual(shape, base_shape_id())


class MetaAttestationTests(unittest.TestCase):
    def test_stable_and_payload_sensitive(self) -> None:
        kwargs = {
            "file_sha": "deadbeef",
            "source_line": 210,
            "meta_chord": CYCLE_210_META_ID,
            "tension_status": "explicit",
        }
        first = meta_attestation_id(**kwargs)
        self.assertEqual(first, meta_attestation_id(**kwargs))
        self.assertNotEqual(
            first, meta_attestation_id(**{**kwargs, "source_line": 211})
        )
        self.assertEqual(first, meta_attestation_id(**kwargs))


class ExistingIdentityUnchangedTests(unittest.TestCase):
    def test_cm_id_is_order_free(self) -> None:
        # Deduplication happens at input validation; cm_id only sorts.
        self.assertEqual(cm_id(["b", "a"]), cm_id(["a", "b"]))

    def test_chord_id_shape_unchanged(self) -> None:
        tension = {"cm1": "+", "cm2": None}
        first = chord_id("cm1", "bridge", "cm2", tension)
        self.assertEqual(first, chord_id("cm1", "bridge", "cm2", tension))
        self.assertNotEqual(
            first, chord_id("cm2", "bridge", "cm1", tension)
        )


if __name__ == "__main__":
    unittest.main()
from __future__ import annotations

import itertools
import unittest

import numpy as np

from mm.ids import base_shape_id
from mm.meta_chords import (
    BASE_SKETCH_PROFILE,
    BASE_TENSION_SKETCH_PROFILE,
    base_channels,
    base_relation_fields,
    relation_level,
    tension_key,
)
from mm.vectors import l2_normalise, unpack_vec

TENSION_STATES = ["+", "-", None]


class ShimConfig:
    embedding_dimensions = 8
    base_sketch = {"d": 8, "m": 64, "seeds": [1, 2, 3]}
    base_tension_sketch = {
        "factor_dims": [8, 8, 8, 4, 4],
        "m": 64,
        "seeds": [4, 5, 6, 7, 8],
    }


def _units(seed: int = 0):
    rng = np.random.default_rng(seed)
    return [l2_normalise(rng.normal(size=8).astype(np.float32)) for _ in range(3)]


class TensionKeyTests(unittest.TestCase):
    def test_all_nine_states(self) -> None:
        keys = {
            tension_key({"cm1": t1, "cm2": t2})
            for t1 in TENSION_STATES
            for t2 in TENSION_STATES
        }
        self.assertEqual(len(keys), 9)
        self.assertIn("p,p", keys)
        self.assertIn("u,u", keys)
        self.assertEqual(tension_key(None), "u,u")

    def test_invalid_state_rejected(self) -> None:
        with self.assertRaises(ValueError):
            tension_key({"cm1": "?", "cm2": "+"})


class LevelTests(unittest.TestCase):
    def test_depth_to_level(self) -> None:
        self.assertEqual(relation_level(0), 13)
        self.assertEqual(relation_level(1), 12)
        self.assertEqual(relation_level(12), 1)

    def test_overflow_rejected(self) -> None:
        with self.assertRaises(ValueError):
            relation_level(13)

    def test_base_relation_fields(self) -> None:
        fields = base_relation_fields("sha256:geom")
        self.assertEqual(fields["depth"], 0)
        self.assertEqual(fields["level"], 13)
        self.assertEqual(fields["geometry_id"], "sha256:geom")
        self.assertEqual(fields["shape_id"], base_shape_id())


class BaseChannelTests(unittest.TestCase):
    def test_fields_are_consistent(self) -> None:
        a, b, c = _units()
        fields = base_channels(ShimConfig(), a, b, c, {"cm1": "+", "cm2": "-"})
        self.assertEqual(fields["sketch_profile"], BASE_SKETCH_PROFILE)
        self.assertEqual(
            fields["tension_sketch_profile"], BASE_TENSION_SKETCH_PROFILE
        )
        self.assertEqual(fields["vector_status"], "ready")
        self.assertEqual(fields["tension_vector_status"], "ready")

        raw = unpack_vec(fields["sketch_raw"])
        unit = unpack_vec(fields["sketch"])
        self.assertAlmostEqual(float(np.linalg.norm(unit)), 1.0, places=5)
        np.testing.assert_allclose(
            raw / np.float32(fields["sketch_norm"]), unit, atol=1e-5
        )

        tension_unit = unpack_vec(fields["sketch_tension"])
        self.assertAlmostEqual(
            float(np.linalg.norm(tension_unit)), 1.0, places=5
        )
        self.assertGreater(fields["sketch_tension_norm"], 0.0)

    def test_nine_tension_states_produce_distinguishable_sketches(self) -> None:
        a, b, c = _units(seed=7)
        sketches = {}
        for t1, t2 in itertools.product(TENSION_STATES, repeat=2):
            fields = base_channels(
                ShimConfig(), a, b, c, {"cm1": t1, "cm2": t2}
            )
            sketches[(t1, t2)] = unpack_vec(fields["sketch_tension"])
        items = list(sketches.items())
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                cosine = float(np.dot(items[i][1], items[j][1]))
                self.assertLess(cosine, 0.999, (items[i][0], items[j][0]))

    def test_baseline_channel_ignores_tension(self) -> None:
        a, b, c = _units(seed=11)
        one = base_channels(ShimConfig(), a, b, c, {"cm1": "+", "cm2": "+"})
        two = base_channels(ShimConfig(), a, b, c, {"cm1": "-", "cm2": None})
        np.testing.assert_array_equal(
            unpack_vec(one["sketch"]), unpack_vec(two["sketch"])
        )
        self.assertGreater(
            float(
                np.max(
                    np.abs(
                        unpack_vec(one["sketch_tension"])
                        - unpack_vec(two["sketch_tension"])
                    )
                )
            ),
            1e-4,
        )


if __name__ == "__main__":
    unittest.main()
from __future__ import annotations

import itertools
import unittest

import numpy as np

from mm.sketch import (
    TENSION_LIFT,
    CountSketch,
    Sketch3,
    SketchN,
    tension_lift,
)
from mm.vectors import NORM_FLOOR, raw_norm_unit

# Small explicit oracle maps from MM-v3.1-Conformance-Fixtures.json.
ORACLE_M = 17
ORACLE_MAPS = [
    {"h": [0, 1], "s": [1, -1]},
    {"h": [0, 3], "s": [1, 1]},
    {"h": [1, 4], "s": [-1, 1]},
    {"h": [0, 2, 5, 7], "s": [1, -1, 1, 1]},
    {"h": [0, 1, 4, 9], "s": [1, 1, -1, 1]},
]
ORACLE_FACTORS = [
    [0.6, 0.8],
    [0.8, -0.6],
    [0.0, 1.0],
]
BASELINE_RAW = [
    0.0, 0.0, 0.0, 0.0, 0.48, -0.6400000000000001, 0.0, -0.36,
    0.48, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
]
TENSION_PLUS_MINUS_RAW = [
    0.48, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.48, -0.6400000000000001, 0.0, -0.36,
]
TENSION_STATES = ["+", "-", None]


def oracle_sketch(*factors: np.ndarray, n_maps: int) -> np.ndarray:
    maps = [
        CountSketch.from_arrays(spec["h"], spec["s"], m=ORACLE_M)
        for spec in ORACLE_MAPS[:n_maps]
    ]
    return SketchN.from_maps(maps, m=ORACLE_M)(*factors)


class TensionLiftTests(unittest.TestCase):
    def test_exact_basis(self) -> None:
        np.testing.assert_array_equal(tension_lift("+"), [1, 0, 0, 0])
        np.testing.assert_array_equal(tension_lift("-"), [0, 0, 0, 1])
        np.testing.assert_array_equal(tension_lift(None), [0.5, 0.5, 0.5, 0.5])

    def test_all_unit_norm(self) -> None:
        for state in TENSION_STATES:
            self.assertAlmostEqual(
                float(np.linalg.norm(tension_lift(state))), 1.0, places=6
            )

    def test_invalid_state(self) -> None:
        with self.assertRaises(ValueError):
            tension_lift("?")

    def test_gram_matches_compatibility_table(self) -> None:
        # K table (plan §6.3): same sign 1, opposite 0, one null 0.5, both null 1.
        def expected(left: str | None, right: str | None) -> float:
            if left is None and right is None:
                return 1.0
            if left is None or right is None:
                return 0.5
            return 1.0 if left == right else 0.0

        for left, right in itertools.product(TENSION_STATES, repeat=2):
            dot = float(np.dot(tension_lift(left), tension_lift(right)))
            self.assertAlmostEqual(dot, expected(left, right), places=6)


class SketchOracleTests(unittest.TestCase):
    def test_baseline_matches_fixture(self) -> None:
        raw = oracle_sketch(*ORACLE_FACTORS, n_maps=3)
        np.testing.assert_allclose(raw.astype(float), BASELINE_RAW, atol=1e-6)
        _raw, norm, unit, reason = raw_norm_unit(raw)
        self.assertEqual(reason, "")
        assert unit is not None
        self.assertAlmostEqual(norm, 1.0, places=6)
        np.testing.assert_allclose(unit.astype(float), BASELINE_RAW, atol=1e-6)

    def test_tension_plus_minus_matches_fixture(self) -> None:
        raw = oracle_sketch(
            *ORACLE_FACTORS,
            tension_lift("+"),
            tension_lift("-"),
            n_maps=5,
        )
        np.testing.assert_allclose(
            raw.astype(float), TENSION_PLUS_MINUS_RAW, atol=1e-6
        )

    def test_nine_tension_states_are_nonzero(self) -> None:
        for left, right in itertools.product(TENSION_STATES, repeat=2):
            raw = oracle_sketch(
                *ORACLE_FACTORS,
                tension_lift(left),
                tension_lift(right),
                n_maps=5,
            )
            self.assertTrue(np.isfinite(raw).all())
            self.assertGreater(float(np.linalg.norm(raw)), NORM_FLOOR)


class Sketch3CompatibilityTests(unittest.TestCase):
    def test_sketch3_equals_generic_three_factor(self) -> None:
        rng = np.random.default_rng(3)
        factors = [
            rng.normal(size=12).astype(np.float32) for _ in range(3)
        ]
        legacy = Sketch3(12, 64, [17, 29, 43])(*factors)
        generic = SketchN([12, 12, 12], 64, [17, 29, 43])(*factors)
        np.testing.assert_array_equal(legacy, generic)

    def test_map_fingerprint_is_stable_and_seed_sensitive(self) -> None:
        a = CountSketch(8, 16, 17)
        b = CountSketch(8, 16, 17)
        c = CountSketch(8, 16, 29)
        self.assertEqual(a.fingerprint(), b.fingerprint())
        self.assertNotEqual(a.fingerprint(), c.fingerprint())

    def test_sketcher_fingerprint_tracks_profiles(self) -> None:
        base = SketchN([4, 4, 4, 4, 4], 64, [1, 2, 3, 4, 5])
        other = SketchN([4, 4, 4, 4, 4], 64, [1, 2, 3, 4, 6])
        self.assertEqual(base.fingerprint(), base.fingerprint())
        self.assertNotEqual(base.fingerprint(), other.fingerprint())


class RawNormUnitTests(unittest.TestCase):
    def test_zero_is_rejected_not_fabricated(self) -> None:
        _raw, norm, unit, reason = raw_norm_unit(np.zeros(8, dtype=np.float32))
        self.assertEqual(norm, 0.0)
        self.assertIsNone(unit)
        self.assertEqual(reason, "zero_sketch_norm")

    def test_nonfinite_is_rejected(self) -> None:
        bad = np.array([1.0, np.nan, 0.0], dtype=np.float32)
        _raw, _norm, unit, reason = raw_norm_unit(bad)
        self.assertIsNone(unit)
        self.assertEqual(reason, "nonfinite_sketch")

    def test_unit_uses_float64_norm(self) -> None:
        raw = np.array([3.0, 4.0], dtype=np.float32)
        stored, norm, unit, reason = raw_norm_unit(raw)
        self.assertEqual(reason, "")
        self.assertEqual(stored.dtype, np.float32)
        self.assertAlmostEqual(norm, 5.0, places=12)
        np.testing.assert_allclose(unit, [0.6, 0.8], rtol=1e-6)


class TensionLiftValuesTests(unittest.TestCase):
    def test_basis_constants_exposed(self) -> None:
        self.assertEqual(TENSION_LIFT["+"], (1.0, 0.0, 0.0, 0.0))
        self.assertEqual(TENSION_LIFT["-"], (0.0, 0.0, 0.0, 1.0))
        self.assertEqual(TENSION_LIFT[None], (0.5, 0.5, 0.5, 0.5))


if __name__ == "__main__":
    unittest.main()
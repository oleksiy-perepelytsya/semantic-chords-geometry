from __future__ import annotations

import itertools
import unittest

from mm.similarity import (
    COMPATIBLE,
    DEFAULT_WEIGHTS,
    EXACT_STATE,
    IGNORE,
    BudgetExceeded,
    DictReader,
    RelationRef,
    RelationScorer,
    ScoringError,
    axis_compatible,
    factor_product,
    evaluate_tension,
    K_pair,
    role_additive,
    tension_factor_product,
)

STATES = ["+", "-", None]


def _ref(node_type, cm1, bridge, cm2, shape, tension=None, rid=None):
    return RelationRef(
        node_type=node_type,
        cm1=cm1,
        bridge=bridge,
        cm2=cm2,
        shape_id=shape,
        tension=tension,
        id=rid,
    )


class TensionTableTests(unittest.TestCase):
    def test_axis_compatible_matches_table(self) -> None:
        expected = {
            ("+", "+"): 1.0,
            ("+", "-"): 0.0,
            ("-", "+"): 0.0,
            ("-", "-"): 1.0,
            ("+", None): 0.5,
            (None, "+"): 0.5,
            ("-", None): 0.5,
            (None, "-"): 0.5,
            (None, None): 1.0,
        }
        for (left, right), value in expected.items():
            self.assertEqual(axis_compatible(left, right), value, (left, right))

    def test_all_81_pairs_reproduce_K(self) -> None:
        for t1x, t2x, t1y, t2y in itertools.product(STATES, STATES, STATES, STATES):
            left = {"cm1": t1x, "cm2": t2x}
            right = {"cm1": t1y, "cm2": t2y}
            expected = axis_compatible(t1x, t1y) * axis_compatible(t2x, t2y)
            self.assertEqual(K_pair(left, right), expected)


class NamedScoreTests(unittest.TestCase):
    def test_product_failure_fixture(self) -> None:
        self.assertAlmostEqual(factor_product(0.1, 1.0, 0.1), 0.01, places=12)
        self.assertAlmostEqual(factor_product(-0.6, 1.0, -0.6), 0.36, places=6)
        self.assertAlmostEqual(role_additive(0.1, 1.0, 0.1), 0.55, places=6)
        self.assertAlmostEqual(role_additive(-0.6, 1.0, -0.6), 0.50, places=6)

    def test_tension_factor_product_applies_K_once(self) -> None:
        self.assertAlmostEqual(
            tension_factor_product(0.1, 1.0, 0.1, 0.5), 0.005, places=9
        )

    def test_weights_default(self) -> None:
        self.assertEqual(DEFAULT_WEIGHTS, (0.25, 0.5, 0.25))


class TensionModeTests(unittest.TestCase):
    def test_ignore_always_one(self) -> None:
        self.assertEqual(evaluate_tension(IGNORE, None, {"cm1": "+", "cm2": "+"}), (1.0, True))
        self.assertEqual(evaluate_tension(IGNORE, {"cm1": "+", "cm2": "+"}, {"cm1": "-", "cm2": None}), (1.0, True))

    def test_compatible_zero_child_contributes_zero_not_ineligible(self) -> None:
        k, eligible = evaluate_tension(
            COMPATIBLE, {"cm1": "+", "cm2": "+"}, {"cm1": "-", "cm2": "+"}
        )
        self.assertEqual(k, 0.0)
        # A zero-compatibility child contributes zero; the candidate stays
        # eligible so other roles can still score (plan §6.3).
        self.assertTrue(eligible)

    def test_compatible_omitted_root_is_one(self) -> None:
        self.assertEqual(evaluate_tension(COMPATIBLE, None, {"cm1": "+", "cm2": "+"}), (1.0, True))

    def test_exact_state_requires_equality(self) -> None:
        self.assertEqual(
            evaluate_tension(EXACT_STATE, {"cm1": "+", "cm2": None}, {"cm1": "+", "cm2": None}),
            (1.0, True),
        )
        k, eligible = evaluate_tension(
            EXACT_STATE, {"cm1": "+", "cm2": None}, {"cm1": None, "cm2": None}
        )
        self.assertEqual(k, 0.0)
        self.assertFalse(eligible)

    def test_exact_state_omitted_is_input_error(self) -> None:
        with self.assertRaises(ScoringError):
            evaluate_tension(EXACT_STATE, None, {"cm1": "+", "cm2": "+"})


class RecursiveScorerTests(unittest.TestCase):
    def setUp(self) -> None:
        base_shape = "s-base"
        meta_shape = "s-meta"
        self.x = _ref("chord", "a1", "b1", "c1", base_shape, {"cm1": "+", "cm2": "+"}, "X")
        self.y = _ref("chord", "a2", "b2", "c2", base_shape, {"cm1": "+", "cm2": "+"}, "Y")
        self.mx = _ref("meta_chord", "X", "X", "X", meta_shape, {"cm1": "+", "cm2": "+"}, "MX")
        self.my = _ref("meta_chord", "Y", "X", "X", meta_shape, {"cm1": "+", "cm2": "+"}, "MY")
        nodes = {r.id: r for r in (self.x, self.y, self.mx, self.my)}
        self.reader = DictReader(
            nodes,
            cm_cosines={("a1", "a2"): 0.9, ("b1", "b2"): 0.5, ("c1", "c2"): 0.1},
        )

    def test_base_self_score_is_one(self) -> None:
        scorer = RelationScorer(self.reader, tension_mode=IGNORE)
        result = scorer.score(self.x, self.x)
        self.assertAlmostEqual(result.score, 1.0, places=6)
        self.assertTrue(result.eligible)

    def test_base_recursive_meta_score(self) -> None:
        scorer = RelationScorer(self.reader, tension_mode=COMPATIBLE)
        result = scorer.score(self.mx, self.my)
        self.assertAlmostEqual(result.score, 0.875, places=6)
        self.assertEqual(result.pairs, 3)  # meta + X/Y + shared X/X (memoized)

    def test_meta_self_is_one(self) -> None:
        scorer = RelationScorer(self.reader, tension_mode=COMPATIBLE)
        self.assertAlmostEqual(scorer.score(self.mx, self.mx).score, 1.0, places=6)

    def test_shape_mismatch_rejected(self) -> None:
        scorer = RelationScorer(self.reader, tension_mode=IGNORE)
        with self.assertRaises(ScoringError):
            scorer.score(self.x, self.mx)

    def test_exact_state_ineligible_on_child_mismatch(self) -> None:
        y2 = _ref("chord", "a2", "b2", "c2", "s-base", {"cm1": "+", "cm2": "-"}, "Y2")
        my2 = _ref("meta_chord", "Y2", "X", "X", "s-meta", {"cm1": "+", "cm2": "+"}, "MY2")
        reader = DictReader(
            {**self.reader.nodes, "Y2": y2, "MY2": my2},
            cm_cosines={("a1", "a2"): 0.9, ("b1", "b2"): 0.5, ("c1", "c2"): 0.1},
        )
        scorer = RelationScorer(reader, tension_mode=EXACT_STATE)
        result = scorer.score(self.mx, my2)
        self.assertFalse(result.eligible)
        self.assertEqual(result.score, 0.0)

    def test_budget_exceeded(self) -> None:
        scorer = RelationScorer(self.reader, tension_mode=IGNORE, pair_budget=2)
        with self.assertRaises(BudgetExceeded):
            scorer.score(self.mx, self.my)

    def test_symmetry(self) -> None:
        scorer = RelationScorer(self.reader, tension_mode=COMPATIBLE)
        forward = scorer.score(self.x, self.y).score
        backward = RelationScorer(self.reader, tension_mode=COMPATIBLE).score(
            self.y, self.x
        ).score
        self.assertAlmostEqual(forward, backward, places=9)


if __name__ == "__main__":
    unittest.main()
from __future__ import annotations

import unittest

from mm.meta_ingest import detect_cycles


class CycleDetectionTests(unittest.TestCase):
    def test_fixture_cycle_and_dependent(self) -> None:
        # Mirrors MM-v3.1-Conformance-Fixtures.json synthetic_topology.cycle.
        edges = {
            "A": ["B", "base0", "base1"],
            "B": ["base0", "A", "base1"],
            "dependent": ["A", "base0", "base1"],
            "independent": ["base0", "base1", "base0"],
        }
        cycle, dependents = detect_cycles(edges)
        self.assertEqual(cycle, ["A", "B"])
        self.assertEqual(dependents, ["dependent"])

    def test_acyclic_graph_has_no_cycles(self) -> None:
        edges = {"a": ["b"], "b": ["c"], "c": ["base"]}
        cycle, dependents = detect_cycles(edges)
        self.assertEqual(cycle, [])
        self.assertEqual(dependents, [])

    def test_self_loop_is_a_cycle(self) -> None:
        cycle, dependents = detect_cycles({"x": ["x"]})
        self.assertEqual(cycle, ["x"])
        self.assertEqual(dependents, [])


if __name__ == "__main__":
    unittest.main()
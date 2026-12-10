from __future__ import annotations

import unittest
from collections import Counter
from pathlib import Path

from mm.meta_ingest import _snapshot_child_id, _split_lines, parse_meta_line

NEMOTRON_OUTPUT = Path("/home/alex/Downloads/20261204-172818.jsonl")


@unittest.skipUnless(
    NEMOTRON_OUTPUT.exists(), "Nemotron output fixture not present"
)
class NemotronAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        data = NEMOTRON_OUTPUT.read_bytes()
        cls.rows = [
            parse_meta_line(i, raw)
            for i, raw in enumerate(_split_lines(data), start=1)
        ]

    def test_conflicting_aliases_are_quarantined(self) -> None:
        import json as _json

        canonical = {
            "node_type": "meta_chord",
            "cm1_id": "sha256:" + "a" * 64,
            "bridge_id": "sha256:" + "b" * 64,
            "cm2_id": "sha256:" + "c" * 64,
            "cm1_chord_id": "sha256:" + "d" * 64,
            "tension": {"cm1": "+", "cm2": "+"},
        }
        row = parse_meta_line(1, _json.dumps(canonical).encode())
        self.assertEqual(row.kind, "malformed")
        self.assertEqual(row.reason, "conflicting_aliases")

    def test_row_kind_counts(self) -> None:
        kinds = Counter(row.kind for row in self.rows)
        self.assertEqual(kinds["candidate"], 242)
        self.assertEqual(kinds["generation_error"], 56)
        self.assertEqual(kinds["malformed"], 2)

    def test_local_id_consistency(self) -> None:
        mismatches = []
        consistent = 0
        for row in self.rows:
            if row.kind != "candidate":
                continue
            candidate = row.candidate
            assert candidate is not None
            ok = True
            for child_id in (candidate.cm1, candidate.bridge, candidate.cm2):
                snapshot = candidate.snapshots.get(child_id)
                try:
                    recomputed = _snapshot_child_id(snapshot)
                except (ValueError, AttributeError, TypeError):
                    recomputed = None
                if recomputed != child_id:
                    ok = False
            if ok:
                consistent += 1
            else:
                mismatches.append(row.source_line)
        self.assertEqual(consistent, 238)
        self.assertEqual(mismatches, [46, 55, 165, 218])

    def test_parent_tension_backfill_lines(self) -> None:
        lines = [
            row.source_line
            for row in self.rows
            if row.kind == "candidate"
            and row.candidate is not None
            and row.candidate.tension_status == "missing_backfilled"
        ]
        self.assertEqual(lines, [80, 116, 119, 140])


if __name__ == "__main__":
    unittest.main()
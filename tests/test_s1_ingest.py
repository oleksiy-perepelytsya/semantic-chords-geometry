from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mm.ingest import SourceIncompleteError, parse_line, read_source, scan_source


def valid_line(**overrides):
    row = {
        "cm1_terms": ["B", "a", "a"],
        "bridge_terms": ["c"],
        "cm2_terms": ["d"],
        "tension": {"cm1": "+", "cm2": None},
        "source_mb_id": "mb1",
        "source_level": 12,
        "author": "model",
        "rationale": "because",
        "grounding_probes": ["p1"],
    }
    row.update(overrides)
    return json.dumps(row)


class S1ParseTests(unittest.TestCase):
    def test_valid_row_normalises_and_sorts_roles(self) -> None:
        record = parse_line(7, valid_line())
        self.assertIsNone(record.issue)
        assert record.row is not None
        self.assertEqual(record.row.cm1_terms, ("a", "b"))
        self.assertEqual(record.row.bridge_terms, ("c",))
        self.assertEqual(record.row.cm2_terms, ("d",))
        self.assertEqual(record.row.tension, {"cm1": "+", "cm2": None})
        self.assertEqual(record.row.tension_status, "explicit")
        self.assertEqual(record.row.source_line, 7)

    def test_missing_tension_is_backfilled(self) -> None:
        record = parse_line(1, valid_line(tension=None))
        self.assertIsNone(record.issue)
        assert record.row is not None
        self.assertEqual(record.row.tension, {"cm1": None, "cm2": None})
        self.assertEqual(record.row.tension_status, "missing_backfilled")

    def test_invalid_tension_is_quarantined(self) -> None:
        record = parse_line(1, valid_line(tension={"cm1": "!", "cm2": "+"}))
        assert record.issue is not None
        self.assertEqual(record.issue.reason, "bad_tension")

    def test_empty_role_is_quarantined(self) -> None:
        record = parse_line(1, valid_line(bridge_terms=[]))
        assert record.issue is not None
        self.assertEqual(record.issue.reason, "empty_role")

    def test_non_object_is_quarantined(self) -> None:
        record = parse_line(1, "[]")
        assert record.issue is not None
        self.assertEqual(record.issue.reason, "not_object")

    def test_bad_term_type_is_quarantined(self) -> None:
        record = parse_line(1, valid_line(cm1_terms=["a", 3]))
        assert record.issue is not None
        self.assertEqual(record.issue.reason, "bad_term_type")

    def test_blank_line_is_quarantined(self) -> None:
        record = parse_line(1, "   ")
        assert record.issue is not None
        self.assertEqual(record.issue.reason, "blank_line")

    def test_theory_of_mind_is_optional_and_normalised(self) -> None:
        record = parse_line(1, valid_line(theory_of_mind="  Alice  Smith "))
        assert record.row is not None
        self.assertEqual(record.row.theory_of_mind, "Alice Smith")

        own = parse_line(1, valid_line())
        assert own.row is not None
        self.assertIsNone(own.row.theory_of_mind)

    def test_bad_theory_of_mind_is_quarantined(self) -> None:
        record = parse_line(1, valid_line(theory_of_mind=7))
        assert record.issue is not None
        self.assertEqual(record.issue.reason, "bad_payload")
        blank = parse_line(1, valid_line(theory_of_mind="   "))
        assert blank.issue is not None
        self.assertEqual(blank.issue.reason, "bad_payload")


class S1SourceTests(unittest.TestCase):
    def test_read_source_hashes_exact_bytes_and_counts_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.jsonl"
            path.write_bytes((valid_line() + "\n" + valid_line() + "\n").encode())
            source = read_source(path)
            self.assertEqual(source.source_rows, 2)
            self.assertTrue(source.ends_with_newline)
            self.assertEqual(len(source.file_sha), 64)

    def test_crlf_is_tolerated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.jsonl"
            path.write_bytes((valid_line() + "\r\n").encode())
            scan = scan_source(path)
            self.assertEqual(scan.source_rows, 1)
            self.assertEqual(scan.valid_rows, 1)

    def test_complete_bad_line_becomes_issue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.jsonl"
            path.write_bytes(b'{"bad": true}\n')
            scan = scan_source(path)
            self.assertEqual(scan.source_rows, 1)
            self.assertEqual(scan.valid_rows, 0)
            self.assertEqual(scan.issues[0].reason, "empty_role")

    def test_partial_final_line_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.jsonl"
            path.write_bytes((valid_line() + "\n" + '{"cm1_terms":').encode())
            with self.assertRaises(SourceIncompleteError):
                scan_source(path)

    def test_valid_final_line_without_newline_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.jsonl"
            path.write_bytes(valid_line().encode())
            scan = scan_source(path)
            self.assertEqual(scan.source_rows, 1)
            self.assertEqual(scan.valid_rows, 1)


if __name__ == "__main__":
    unittest.main()

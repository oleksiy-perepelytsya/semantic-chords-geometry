from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mm.authoring import (
    AuthoringError,
    append_authored_row,
    build_authored_row,
    derived_ids,
)
from mm.config import load_config
from mm.ids import attestation_id, chord_id, cm_id, term_id
from mm.ingest import iter_scan, scan_sources
from mm.writer import (
    BuildUnavailableError,
    _flock_gate,
    _open_lock,
    _release,
    gate_lock_path,
)


def valid_line(**overrides) -> str:
    row = {
        "cm1_terms": ["Ash", "ash"],
        "bridge_terms": ["Fire"],
        "cm2_terms": ["Dust"],
        "tension": {"cm1": "+", "cm2": None},
        "author": "test-model",
    }
    row.update(overrides)
    return json.dumps(row)


class BuildAuthoredRowTests(unittest.TestCase):
    def test_normalises_roles_tension_and_optional_fields(self) -> None:
        row = build_authored_row(
            cm1_terms=["Ash", "ash"],
            bridge_terms="Fire",
            cm2_terms=["Dust"],
            author="test-model",
            rationale="because",
            tension={"cm1": "+", "cm2": None},
            theory_of_mind="  Alice  Smith ",
        )
        self.assertEqual(row["cm1_terms"], ["ash"])
        self.assertEqual(row["bridge_terms"], ["fire"])
        self.assertEqual(row["cm2_terms"], ["dust"])
        self.assertEqual(row["tension"], {"cm1": "+", "cm2": None})
        self.assertEqual(row["theory_of_mind"], "Alice Smith")
        self.assertNotIn("grounding_probes", row)
        self.assertNotIn("source_mb_id", row)
        self.assertIn("_authored_at", row)

    def test_theory_of_mind_is_optional_and_validated(self) -> None:
        own = build_authored_row(
            cm1_terms=["a"], bridge_terms=["b"], cm2_terms=["c"],
            author="m",
        )
        self.assertNotIn("theory_of_mind", own)
        with self.assertRaises(AuthoringError):
            build_authored_row(
                cm1_terms=["a"], bridge_terms=["b"], cm2_terms=["c"],
                author="m", theory_of_mind="   ",
            )

    def test_missing_tension_backfills_to_nulls(self) -> None:
        row = build_authored_row(
            cm1_terms=["a"], bridge_terms=["b"], cm2_terms=["c"],
            author="m",
        )
        self.assertEqual(row["tension"], {"cm1": None, "cm2": None})

    def test_rejects_empty_role_bad_tension_and_missing_author(self) -> None:
        with self.assertRaises(AuthoringError):
            build_authored_row(
                cm1_terms=[], bridge_terms=["b"], cm2_terms=["c"], author="m"
            )
        with self.assertRaises(AuthoringError):
            build_authored_row(
                cm1_terms=["a"], bridge_terms=["b"], cm2_terms=["c"],
                author="m", tension={"cm1": "!", "cm2": "+"},
            )
        with self.assertRaises(AuthoringError):
            build_authored_row(
                cm1_terms=["a"], bridge_terms=["b"], cm2_terms=["c"], author="  "
            )

    def test_derived_ids_match_the_id_helpers(self) -> None:
        row = build_authored_row(
            cm1_terms=["a", "b"], bridge_terms=["c"], cm2_terms=["d"],
            author="m", tension={"cm1": "+", "cm2": "-"},
        )
        ids = derived_ids(row)
        cm1 = cm_id(["a", "b"])
        bridge = cm_id(["c"])
        cm2 = cm_id(["d"])
        self.assertEqual(ids["cm1"], cm1)
        self.assertEqual(ids["bridge"], bridge)
        self.assertEqual(ids["cm2"], cm2)
        self.assertEqual(
            ids["chord"],
            chord_id(cm1, bridge, cm2, {"cm1": "+", "cm2": "-"}),
        )
        self.assertEqual(ids["terms"]["a"], term_id("a"))


class AppendAuthoredRowTests(unittest.TestCase):
    def setUp(self) -> None:
        # The overlay append path checks the live graph's persistent state.
        # Unit tests isolate that check; the OS-gate test below still exercises
        # the admission barrier directly.
        patcher = patch("mm.authoring._assert_serving_admits", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _config(self, tmp: str):
        return load_config(authored_path=str(Path(tmp) / "authored.jsonl"))

    def test_appends_canonical_row_and_is_idempotent_per_author(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = self._config(tmp)
            row = build_authored_row(
                cm1_terms=["a"], bridge_terms=["b"], cm2_terms=["c"],
                author="model-1",
            )
            first = append_authored_row(config, row)
            self.assertFalse(first["duplicate"])
            self.assertEqual(first["line"], 1)

            second = append_authored_row(config, row)
            self.assertTrue(second["duplicate"])
            self.assertEqual(second["line"], 1)

            path = Path(first["authored_path"])
            self.assertEqual(len(path.read_text().splitlines()), 1)

            other = build_authored_row(
                cm1_terms=["a"], bridge_terms=["b"], cm2_terms=["c"],
                author="model-2",
            )
            third = append_authored_row(config, other)
            self.assertFalse(third["duplicate"])
            self.assertEqual(third["line"], 2)

    def test_append_refused_while_maintenance_holds_the_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = self._config(tmp)
            row = build_authored_row(
                cm1_terms=["a"], bridge_terms=["b"], cm2_terms=["c"],
                author="m",
            )
            handle = _open_lock(gate_lock_path(config))
            try:
                _flock_gate(handle, exclusive=True, timeout=0.0)
                with self.assertRaises(BuildUnavailableError):
                    append_authored_row(config, row)
            finally:
                _release(handle)

    def test_theory_of_mind_distinguishes_rows_and_survives_append(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = self._config(tmp)
            own = build_authored_row(
                cm1_terms=["a"], bridge_terms=["b"], cm2_terms=["c"],
                author="m",
            )
            about_alice = build_authored_row(
                cm1_terms=["a"], bridge_terms=["b"], cm2_terms=["c"],
                author="m", theory_of_mind="Alice",
            )
            append_authored_row(config, own)
            appended = append_authored_row(config, about_alice)
            self.assertFalse(appended["duplicate"])
            self.assertEqual(appended["line"], 2)
            self.assertEqual(appended["row"]["theory_of_mind"], "Alice")

    def test_appended_file_scans_as_valid_rows_with_own_file_sha(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = self._config(tmp)
            row = build_authored_row(
                cm1_terms=["a"], bridge_terms=["b"], cm2_terms=["c"],
                author="model-1",
            )
            appended = append_authored_row(config, row)
            primary = Path(tmp) / "primary.jsonl"
            primary.write_text(valid_line() + "\n", encoding="utf-8")

            scan = scan_sources([primary, appended["authored_path"]])
            self.assertEqual(scan.source_rows, 2)
            rows = [r.row for r in iter_scan(scan) if r.row is not None]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0].file_sha, scan.files[0].file_sha)
            self.assertEqual(rows[1].file_sha, scan.files[1].file_sha)
            self.assertNotEqual(rows[0].file_sha, rows[1].file_sha)

            # Same line number in both files must not collide in attestation ids.
            att_primary = attestation_id(
                file_sha=rows[0].file_sha,
                source_line=1,
                cm1="a", bridge="b", cm2="c",
                tension={"cm1": None, "cm2": None},
                tension_status="missing_backfilled",
                source_mb_id=None, source_level=None,
            )
            att_authored = attestation_id(
                file_sha=rows[1].file_sha,
                source_line=1,
                cm1="a", bridge="b", cm2="c",
                tension={"cm1": None, "cm2": None},
                tension_status="missing_backfilled",
                source_mb_id=None, source_level=None,
            )
            self.assertNotEqual(att_primary, att_authored)


class SnapshotShaTests(unittest.TestCase):
    def test_empty_overlay_keeps_primary_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            primary = Path(tmp) / "primary.jsonl"
            primary.write_text(valid_line() + "\n", encoding="utf-8")
            overlay = Path(tmp) / "authored.jsonl"
            overlay.write_text("", encoding="utf-8")

            single = scan_sources([primary])
            with_overlay = scan_sources([primary, overlay])
            self.assertEqual(
                with_overlay.snapshot_sha, single.snapshot_sha
            )

    def test_missing_overlay_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            primary = Path(tmp) / "primary.jsonl"
            primary.write_text(valid_line() + "\n", encoding="utf-8")
            missing = Path(tmp) / "nope.jsonl"

            scan = scan_sources([primary, missing])
            self.assertEqual(scan.source_rows, 1)
            self.assertEqual(scan.snapshot_sha, scan.files[0].file_sha)
            self.assertEqual(scan.source_paths, (primary,))

    def test_nonempty_overlay_changes_snapshot_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            primary = Path(tmp) / "primary.jsonl"
            primary.write_text(valid_line() + "\n", encoding="utf-8")
            overlay = Path(tmp) / "authored.jsonl"
            overlay.write_text(valid_line(author="other") + "\n", encoding="utf-8")

            scan = scan_sources([primary, overlay])
            self.assertNotEqual(scan.snapshot_sha, scan.files[0].file_sha)
            self.assertEqual(scan.source_rows, 2)


if __name__ == "__main__":
    unittest.main()

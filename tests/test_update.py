from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from mm import update


class UpdateSnapshotTests(unittest.TestCase):
    def test_stages_share_one_source_scan(self) -> None:
        """The source is read once; every stage gets the same frozen snapshot.

        Re-reading per stage races with the ingest writer and makes S3 ask for
        term vectors that S2 never saw.
        """
        scan = object()
        stage_result = {"ok": True}
        with (
            patch.object(update, "load_config", return_value=Mock()),
            patch.object(update, "scan_sources", return_value=scan) as scan_mock,
            patch.object(update, "write_build_meta", return_value=stage_result),
            patch.object(update, "run_s1", return_value=stage_result) as s1,
            patch.object(update, "run_s2", return_value=stage_result) as s2,
            patch.object(update, "run_s3", return_value=stage_result) as s3,
            patch.object(update, "run_s4", return_value=stage_result) as s4,
        ):
            self.assertEqual(update.main(["--dry-run"]), 0)

        scan_mock.assert_called_once()
        for stage in (s1, s2, s3, s4):
            self.assertIs(stage.call_args.kwargs["scan"], scan)


if __name__ == "__main__":
    unittest.main()
from __future__ import annotations

import unittest
from unittest.mock import Mock

from pymongo.errors import NetworkTimeout, OperationFailure

from mm.db import BUILD_TIMEOUT_MS, retry_mongo, scan_ids


class ScanIdsTests(unittest.TestCase):
    def test_scan_projects_only_ids_and_closes_cursor(self) -> None:
        collection = Mock()
        cursor = collection.find.return_value
        cursor.batch_size.return_value = cursor
        cursor.__iter__ = Mock(return_value=iter([{"_id": "a"}, {"_id": "b"}]))
        self.assertEqual(scan_ids(collection, {"node_type": "term"}), {"a", "b"})
        collection.find.assert_called_once_with({"node_type": "term"}, {"_id": 1})
        cursor.batch_size.assert_called_once_with(2_000)
        cursor.close.assert_called_once()
        collection.distinct.assert_not_called()

    def test_retry_reopens_scan_after_cursor_failure(self) -> None:
        collection = Mock()
        first, second = Mock(), Mock()
        collection.find.side_effect = [first, second]
        first.batch_size.return_value = first
        second.batch_size.return_value = second

        def interrupted():
            yield {"_id": "partial"}
            raise NetworkTimeout("getMore failed")

        first.__iter__ = Mock(return_value=interrupted())
        second.__iter__ = Mock(return_value=iter([{"_id": "complete"}]))
        self.assertEqual(
            retry_mongo(lambda: scan_ids(collection), base_delay=0), {"complete"}
        )
        first.close.assert_called_once()
        second.close.assert_called_once()


class RetryMongoTests(unittest.TestCase):
    def test_distinct_size_limit_is_not_retried(self) -> None:
        operation = Mock(side_effect=OperationFailure("distinct too big", 31299))
        with self.assertRaises(OperationFailure):
            retry_mongo(operation, base_delay=0)
        operation.assert_called_once()

    def test_returns_first_successful_result(self) -> None:
        calls = []

        def operation() -> str:
            calls.append(1)
            return "ok"

        self.assertEqual(retry_mongo(operation, label="test"), "ok")
        self.assertEqual(len(calls), 1)

    def test_retries_transient_failures_then_succeeds(self) -> None:
        attempts = []

        def operation() -> int:
            attempts.append(1)
            if len(attempts) < 3:
                raise NetworkTimeout("timed out")
            return len(attempts)

        result = retry_mongo(
            operation, attempts=4, base_delay=0.0, label="test"
        )
        self.assertEqual(result, 3)
        self.assertEqual(len(attempts), 3)

    def test_raises_after_exhausting_attempts(self) -> None:
        def operation() -> None:
            raise NetworkTimeout("timed out")

        with self.assertRaises(NetworkTimeout):
            retry_mongo(operation, attempts=2, base_delay=0.0, label="test")

    def test_build_timeout_is_generous(self) -> None:
        self.assertGreaterEqual(BUILD_TIMEOUT_MS, 60_000)


if __name__ == "__main__":
    unittest.main()

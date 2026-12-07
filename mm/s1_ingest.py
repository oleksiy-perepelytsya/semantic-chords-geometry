"""S1: scan the chord corpus, quarantine bad rows, and record source metadata."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from pymongo.errors import PyMongoError

from mm.config import Config, load_config
from mm.db import BUILD_TIMEOUT_MS, connect
from mm.ids import H
from mm.ingest import (
    IngestIssue,
    SourceIncompleteError,
    SourceScan,
    scan_sources,
)
from mm.writer import writer_session

BUILD_ID = "build"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _quarantine_document(
    source_path: str,
    file_sha: str,
    issue: IngestIssue,
    created_at: datetime,
) -> dict[str, Any]:
    return {
        "_id": H("quarantine", [file_sha, issue.source_line]),
        "source_path": source_path,
        "file_sha": file_sha,
        "source_line": issue.source_line,
        "reason": issue.reason,
        "detail": issue.detail,
        "raw_line": issue.raw_line,
        "created_at": created_at,
    }


def run_s1(
    config: Config, *, dry_run: bool = False, scan: SourceScan | None = None
) -> dict[str, Any]:
    """Run S1. Re-running is safe; the source file is the full snapshot."""
    config.validate_database()
    started = time.perf_counter()
    scan = scan if scan is not None else scan_sources(config.source_paths)
    source = scan.source
    source_rows = scan.source_rows
    issues = scan.issues
    valid_rows = scan.valid_rows

    if source_rows == 0:
        raise ValueError(f"source file is empty: {source.path}")
    if valid_rows == 0:
        raise ValueError(f"source file has no valid rows: {source.path}")

    reasons = Counter(issue.reason for issue in issues)
    source_path = str(source.path)
    snapshot_sha = scan.snapshot_sha
    files_meta = [
        {
            "path": str(item.path),
            "file_sha": item.file_sha,
            "bytes": len(item.data),
            "rows": len(item.lines),
        }
        for item in (scan.files or (source,))
    ]
    path_by_sha = {item["file_sha"]: item["path"] for item in files_meta}
    source_paths = [item["path"] for item in files_meta]
    now = _utcnow()

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "source_path": source_path,
            "file_sha": snapshot_sha,
            "files": files_meta,
            "source_rows": source_rows,
            "valid_rows": valid_rows,
            "quarantined_rows": len(issues),
            "quarantine_reasons": dict(sorted(reasons.items())),
            "quarantine_preview": [
                {
                    "source_line": issue.source_line,
                    "reason": issue.reason,
                    "detail": issue.detail,
                }
                for issue in issues[:10]
            ],
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    client = connect(config.mongo.uri, timeout_ms=BUILD_TIMEOUT_MS)
    try:
        db = client[config.mongo.database]
        meta = db[config.mongo.meta]
        existing = meta.find_one({"_id": BUILD_ID})
        if existing is None:
            raise RuntimeError("bary_meta build document missing; run S0 first")

        previous_sha = existing.get("source", {}).get("file_sha")
        previous_path = existing.get("source", {}).get("path")
        source_changed = (
            previous_sha is not None
            and (previous_sha != snapshot_sha or previous_path != source_path)
        )

        quarantine = db[config.mongo.quarantine]
        quarantine.delete_many({"source_path": {"$in": source_paths}})
        if issues:
            quarantine.insert_many(
                [
                    _quarantine_document(
                        path_by_sha.get(issue.file_sha, source_path),
                        issue.file_sha or snapshot_sha,
                        issue,
                        now,
                    )
                    for issue in issues
                ]
            )

        set_fields: dict[str, Any] = {
            "source.path": source_path,
            "source.file_sha": snapshot_sha,
            "source.bytes": len(source.data),
            "source.encoding": "utf-8",
            "source.scanned_at": now,
            "source.rows": source_rows,
            "source.valid_rows": valid_rows,
            "source.quarantined_rows": len(issues),
            "source.files": files_meta,
            "counts.source_rows": source_rows,
            "counts.valid_rows": valid_rows,
            "counts.quarantined_rows": len(issues),
            "status": "s1_done",
            "updated_at": now,
            "stages.s1": {
                "status": "done",
                "at": now,
                "file_sha": snapshot_sha,
                "source_path": source_path,
                "source_rows": source_rows,
                "valid_rows": valid_rows,
                "quarantined_rows": len(issues),
            },
        }
        if source_changed:
            for stage in ("s2", "s3", "s4"):
                set_fields[f"stages.{stage}"] = {
                    "status": "stale",
                    "reason": "source_changed",
                    "at": now,
                }

        meta.update_one({"_id": BUILD_ID}, {"$set": set_fields})

        return {
            "ok": True,
            "dry_run": False,
            "source_path": source_path,
            "file_sha": snapshot_sha,
            "files": files_meta,
            "source_rows": source_rows,
            "valid_rows": valid_rows,
            "quarantined_rows": len(issues),
            "quarantine_reasons": dict(sorted(reasons.items())),
            "source_changed": source_changed,
            "downstream_stale": source_changed,
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        }
    finally:
        client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ModelMemory S1: ingest, normalise, and quarantine source rows."
    )
    parser.add_argument("--config", default=None, help="Path to flat build config JSON.")
    parser.add_argument("--uri", default=None, help="Override MongoDB URI.")
    parser.add_argument("--database", default=None, help="Override database name.")
    parser.add_argument("--source", default=None, help="Override source JSONL path.")
    parser.add_argument(
        "--authored", default=None, help="Override the authored overlay JSONL path."
    )
    parser.add_argument("--dry-run", action="store_true", help="Scan without writing.")
    args = parser.parse_args(argv)

    try:
        config = load_config(
            args.config,
            uri=args.uri,
            database=args.database,
            source_path=args.source,
            authored_path=args.authored,
        )
        with writer_session(config, operation="s1", dry_run=args.dry_run):
            result = run_s1(config, dry_run=args.dry_run)
    except (ValueError, RuntimeError, FileNotFoundError, PyMongoError) as exc:
        print(f"S1 failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

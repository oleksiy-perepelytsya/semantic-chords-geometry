"""One-command update entry point.

The source corpus is expected to change over time. This command reconciles the
current file snapshot into MongoDB and is safe to run repeatedly. It runs the
full S0–S4 chain: bootstrap, ingest, terms, CMs, chords, and attestations.
"""

from __future__ import annotations

import argparse
import json
import sys

from pymongo.errors import PyMongoError

from mm.config import load_config
from mm.ingest import scan_sources
from mm.s0_bootstrap import write_build_meta
from mm.s1_ingest import run_s1
from mm.s2_terms import run_s2, s2_is_running
from mm.s3_cm import run_s3, s3_is_running
from mm.s4_chords import run_s4, s4_is_running


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ModelMemory update: reconcile the current source snapshot."
    )
    parser.add_argument("--config", default=None, help="Path to flat build config JSON.")
    parser.add_argument("--uri", default=None, help="Override MongoDB URI.")
    parser.add_argument("--database", default=None, help="Override database name.")
    parser.add_argument("--source", default=None, help="Override source JSONL path.")
    parser.add_argument(
        "--authored", default=None, help="Override the authored overlay JSONL path."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and report without creating collections or writing documents.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace config metadata and rebuild stages even when current.",
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(
            args.config,
            uri=args.uri,
            database=args.database,
            source_path=args.source,
            authored_path=args.authored,
        )
        if not args.dry_run and s2_is_running(config):
            raise RuntimeError(
                "S2 is already running; wait for it to finish or stop it "
                "before running mm.update"
            )
        if not args.dry_run and s3_is_running(config):
            raise RuntimeError(
                "S3 is already running; wait for it to finish or stop it "
                "before running mm.update"
            )
        if not args.dry_run and s4_is_running(config):
            raise RuntimeError(
                "S4 is already running; wait for it to finish or stop it "
                "before running mm.update"
            )

        s0_result = write_build_meta(
            config, force=args.force, dry_run=args.dry_run
        )
        # Read the source snapshot once and share it with every stage. Re-reading
        # per stage races with the ingest writer: a file replaced between S2 and
        # S3 makes S3 demand vectors for terms S2 never saw.
        scan = scan_sources(config.source_paths)
        s1_result = run_s1(config, dry_run=args.dry_run, scan=scan)
        s2_result = run_s2(
            config, dry_run=args.dry_run, force=args.force, scan=scan
        )
        s3_result = run_s3(
            config, dry_run=args.dry_run, force=args.force, scan=scan
        )
        s4_result = run_s4(
            config, dry_run=args.dry_run, force=args.force, scan=scan
        )
    except (ValueError, RuntimeError, FileNotFoundError, PyMongoError) as exc:
        print(f"update failed: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "dry_run": args.dry_run,
                "database": config.mongo.database,
                "config_sha": config.config_sha,
                "s0": s0_result,
                "s1": s1_result,
                "s2": s2_result,
                "s3": s3_result,
                "s4": s4_result,
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""One-command update entry point.

Reconciles the current source snapshot into MongoDB and is safe to run
repeatedly.  The whole S0-S4 chain runs under one global writer session: a
non-expiring OS writer mutex, an exclusive serving lease, and persistent
``bary_meta`` state so concurrent writers and live readers fail closed.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from pymongo.errors import PyMongoError

from mm.config import Config, load_config
from mm.db import BUILD_TIMEOUT_MS, connect
from mm.ingest import scan_sources
from mm.s0_bootstrap import write_build_meta
from mm.s1_ingest import run_s1
from mm.s2_terms import run_s2, s2_is_running
from mm.s3_cm import run_s3, s3_is_running
from mm.s4_chords import run_s4, s4_is_running
from mm.writer import GraphStateStore, assert_schema, writer_session


def _run_chain(
    config: Config,
    *,
    dry_run: bool,
    force: bool,
    recenter: bool = False,
    adopt_cache: bool = False,
) -> dict[str, Any]:
    """Run S0-S4 against one frozen source snapshot."""
    s0_result = write_build_meta(config, force=force, dry_run=dry_run)
    # Read the source snapshot once and share it with every stage. Re-reading
    # per stage races with the ingest writer: a file replaced between S2 and
    # S3 makes S3 demand vectors for terms S2 never saw.
    scan = scan_sources(config.source_paths)
    s1_result = run_s1(config, dry_run=dry_run, scan=scan)
    s2_result = run_s2(
        config,
        dry_run=dry_run,
        force=force,
        recenter=recenter,
        adopt_cache=adopt_cache,
        scan=scan,
    )
    s3_result = run_s3(config, dry_run=dry_run, force=force, scan=scan)
    s4_result = run_s4(config, dry_run=dry_run, force=force, scan=scan)
    return {
        "s0": s0_result,
        "s1": s1_result,
        "s2": s2_result,
        "s3": s3_result,
        "s4": s4_result,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ModelMemory update: reconcile the current source snapshot."
    )
    parser.add_argument("--config", default=None, help="Path to build config JSON.")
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
    parser.add_argument(
        "--recenter",
        action="store_true",
        help="Recompute mu over every retained term and re-center them.",
    )
    parser.add_argument(
        "--adopt-cache",
        action="store_true",
        help="Force adoption of alias-only cache rows even when the resolved "
        "model digest differs from the recorded generation (records provenance).",
    )
    args = parser.parse_args(argv)

    client = None
    try:
        config = load_config(
            args.config,
            uri=args.uri,
            database=args.database,
            source_path=args.source,
            authored_path=args.authored,
        )
        if not args.dry_run:
            for name, check in (
                ("S2", s2_is_running),
                ("S3", s3_is_running),
                ("S4", s4_is_running),
            ):
                if check(config):
                    raise RuntimeError(
                        f"{name} is already running; wait for it to finish or "
                        "stop it before running mm.update"
                    )

        if args.dry_run:
            results = _run_chain(
                config,
                dry_run=True,
                force=args.force,
                recenter=args.recenter,
                adopt_cache=args.adopt_cache,
            )
        else:
            client = connect(config.mongo.uri, timeout_ms=BUILD_TIMEOUT_MS)
            meta = client[config.mongo.database][config.mongo.meta]
            assert_schema(config, meta)
            store = GraphStateStore(config, meta)
            with writer_session(
                config, operation="update", state_store=store
            ):
                results = _run_chain(
                    config,
                    dry_run=False,
                    force=args.force,
                    recenter=args.recenter,
                    adopt_cache=args.adopt_cache,
                )
    except (ValueError, RuntimeError, FileNotFoundError, PyMongoError) as exc:
        print(f"update failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if client is not None:
            client.close()

    print(
        json.dumps(
            {
                "ok": True,
                "dry_run": args.dry_run,
                "database": config.mongo.database,
                "config_sha": config.config_sha,
                **results,
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
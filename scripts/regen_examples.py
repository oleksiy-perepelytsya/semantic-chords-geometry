#!/usr/bin/env python3
"""Regenerate OBJECT_EXAMPLES.md from the actual built documents.

The plan requires examples to be generated from real ``bary_memory`` and
``bary_attestations`` documents after S4, never hand-edited.  The example row is
line 2152 (1-based) of the source JSONL unless ``--line`` is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mm.config import load_config  # noqa: E402
from mm.db import connect  # noqa: E402
from mm.ids import attestation_id, chord_id, cm_id, term_id  # noqa: E402
from mm.ingest import iter_scan, scan_sources  # noqa: E402


def _summary(doc: dict[str, Any], vector_field: str, dim: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in doc.items():
        if key == vector_field:
            result[key] = f"<{dim}-d float32, BSON subtype 9>"
        else:
            result[key] = value
    return result


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def _find_line(records: list[Any], line: int) -> Any:
    for record in records:
        if record.row is not None and record.row.source_line == line:
            return record
    raise SystemExit(f"source line {line} is not a valid row")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--line", type=int, default=2152)
    parser.add_argument(
        "--output",
        default=str(ROOT.parent / "OBJECT_EXAMPLES.md"),
        help="Markdown output path.",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    scan = scan_sources(config.source_paths)
    records = list(iter_scan(scan))
    record = _find_line(records, args.line)
    row = record.row
    assert row is not None
    raw = json.loads(scan.source.lines[args.line - 1].decode("utf-8"))
    file_sha = row.file_sha

    cm1 = cm_id(row.cm1_terms)
    bridge = cm_id(row.bridge_terms)
    cm2 = cm_id(row.cm2_terms)
    chord = chord_id(cm1, bridge, cm2, row.tension)
    att_id = attestation_id(
        file_sha=file_sha,
        source_line=row.source_line,
        cm1=cm1,
        bridge=bridge,
        cm2=cm2,
        tension=row.tension,
        tension_status=row.tension_status,
        source_mb_id=row.source_mb_id,
        source_level=row.source_level,
    )

    client = connect(config.mongo.uri)
    try:
        db = client[config.mongo.database]
        nodes = db[config.mongo.nodes]
        attestations = db[config.mongo.attestations]

        term_ids: list[str] = []
        for role in (row.cm1_terms, row.bridge_terms, row.cm2_terms):
            for term in role:
                tid = term_id(term)
                if tid not in term_ids:
                    term_ids.append(tid)
        term_docs = {
            tid: nodes.find_one({"_id": tid, "node_type": "term"})
            for tid in term_ids
        }
        cm_docs = {
            "cm1": nodes.find_one({"_id": cm1, "node_type": "cm"}),
            "bridge": nodes.find_one({"_id": bridge, "node_type": "cm"}),
            "cm2": nodes.find_one({"_id": cm2, "node_type": "cm"}),
        }
        chord_doc = nodes.find_one({"_id": chord, "node_type": "chord"})
        att_doc = attestations.find_one(
            {"file_sha": file_sha, "source_line": row.source_line}
        )
        if not chord_doc or not att_doc or any(doc is None for doc in cm_docs.values()):
            raise SystemExit("built documents are missing; run mm.update first")

        multi_record = next(
            (
                candidate
                for candidate in records
                if candidate.row is not None
                and candidate.row.source_line == 2
                and len(candidate.row.bridge_terms) > 1
            ),
            None,
        )
        if multi_record is None:
            multi_record = next(
                (
                    candidate
                    for candidate in records
                    if candidate.row is not None
                    and len(candidate.row.bridge_terms) > 1
                ),
                None,
            )
        multi_doc = None
        multi_terms: tuple[str, ...] = ()
        multi_id = None
        if multi_record is not None and multi_record.row is not None:
            multi_terms = tuple(sorted(multi_record.row.bridge_terms))
            multi_id = cm_id(multi_terms)
            multi_doc = nodes.find_one({"_id": multi_id, "node_type": "cm"})

        lines: list[str] = [
            "# ModelMemory object examples — L15 / L14 / L13",
            "",
            "Generated from the live `model_memory` build. Do not hand-edit the",
            "IDs below; regenerate this file from MongoDB instead.",
            "",
            f"- Source: `{config.source_path}`",
            f"- Source SHA-256: `{file_sha}`",
            f"- Example row: **line {row.source_line}** (1-based)",
            f"- Schema: `{config.schema_version}`, ID scheme: `{config.id_scheme}`",
            "",
            "The source row is normalised with NFKC, casefold, trim, and whitespace",
            "collapsing. All vectors are stored as BSON binary subtype 9 (float32).",
            "",
            "---",
            "",
            "## 1. Raw ingest row",
            "",
            "```json",
            _json(raw),
            "```",
            "",
            "## 2. Structural IDs",
            "",
            "The three roles are independently sorted and hashed. Role order is",
            "semantic only on the chord; it is not encoded in the CM IDs.",
            "",
            "```text",
            f"cm1_id  = {cm1}",
            f"bridge  = {bridge}",
            f"cm2_id  = {cm2}",
            f"chord_id = {chord}",
            f"att_id   = {att_id}",
            "```",
            "",
            "## 3. Term nodes (L15)",
            "",
            "Each unique normalised term is one term node. The vector is centred",
            "and L2-normalised by S2; the binary payload is summarized here.",
            "",
        ]
        for tid in term_ids:
            doc = term_docs[tid]
            lines.extend(["```json", _json(_summary(doc, "vector", 1024)), "```", ""])
        lines.extend(
            [
                "| text | term_id | norm |",
                "|---|---|---|",
            ]
        )
        for tid in term_ids:
            doc = term_docs[tid]
            lines.append(f"| `{doc['text']}` | `{tid}` | `{doc['norm']}` |")
        lines.extend(
            [
                "",
                "No `df`, `vhash`, `idx`, or order fields are stored.",
                "",
                "## 4. CM nodes (L14)",
                "",
                "A CM is a role-free centroid node. Its `terms` payload is a sorted",
                "list of term IDs. The centroid is the unweighted mean of the term",
                "vectors, L2-normalised; no per-term weight or `n_terms` is stored.",
                "",
            ]
        )
        for role in ("cm1", "bridge", "cm2"):
            lines.extend(
                ["```json", _json(_summary(cm_docs[role], "vector", 1024)), "```", ""]
            )
        lines.extend(
            [
                "| role | cm_id | terms | ns |",
                "|---|---|---|---|",
            ]
        )
        for role in ("cm1", "bridge", "cm2"):
            doc = cm_docs[role]
            lines.append(
                f"| `{role}` | `{doc['_id']}` | "
                f"`{json.dumps(doc['terms'])}` | `{doc['ns']}` |"
            )
        lines.extend(
            [
                "",
                "No `ordered_alias`, `position`, `n_terms`, weights, or compactness",
                "fields are stored.",
                "",
                "## 5. Chord node (L13)",
                "",
                "The chord is the relation node `cm1 ↔ bridge ↔ cm2` with tension.",
                "Role order is semantic and is never sorted. Tension is part of the",
                "chord identity; it is not part of the stored sketch in this phase.",
                "",
                "```json",
                _json(_summary(chord_doc, "sketch", 4096)),
                "```",
                "",
                "### Chord identity",
                "",
                "```text",
                'chord_id = H("chord", [cm1_id, bridge_id, cm2_id, [t1, t2]])',
                "```",
                "",
                "The chord stores `cm1`, `bridge`, `cm2`, `tension`, `n_attest`, and",
                "a 4096-d `sketch`. It does not store term lists and does not have a",
                "`vector` field.",
                "",
                "### Sketch",
                "",
                "```text",
                "a = centroid(cm1)",
                "b = centroid(bridge)",
                "d = centroid(cm2)",
                "s = L2_normalise(sketch3(a, b, d))",
                "```",
                "",
                "`sketch3` uses three independent CountSketch maps with seeds",
                "`[17, 29, 43]` and `m = 4096`. The dense `a ⊗ b ⊗ d` object is never",
                "materialised.",
                "",
                "## 6. Attestation",
                "",
                "One attestation is stored per valid source row. It links the chord",
                "back to the exact snapshot row. Payload fields are retrievable but do",
                "not participate in `att_id`.",
                "",
                "```json",
                _json(att_doc),
                "```",
                "",
                "```text",
                'att_id = H("att", [',
                "  file_sha, source_line,",
                "  cm1_id, bridge_id, cm2_id, [t1, t2],",
                "  tension_status, source_mb_id, source_level",
                "])",
                "```",
                "",
                "`att_id` deliberately excludes `author`, `rationale`, and",
                "`grounding_probes`. There is no `array_index` in this build and no",
                "stored `authority`; authority is report-only.",
                "",
            ]
        )
        if multi_doc is not None and multi_record is not None and multi_record.row:
            lines.extend(
                [
                    "## 7. Multi-term CM example",
                    "",
                    f"Source line {multi_record.row.source_line} has a multi-term",
                    "bridge. Its CM identity is the sorted term set:",
                    "",
                    "```text",
                    f"terms = {json.dumps(list(multi_terms), ensure_ascii=False)}",
                    f"cm_id = {multi_id}",
                    "```",
                    "",
                    "```json",
                    _json(_summary(multi_doc, "vector", 1024)),
                    "```",
                    "",
                    "There is no authored-order alias: the source order is not stored",
                    "and cannot change the CM ID or vector.",
                    "",
                ]
            )
        lines.extend(
            [
                "## 8. What is not stored",
                "",
                "- MB hierarchy nodes (L12–L1).",
                "- `df`, `idx`, `vhash`, `n_terms`, per-term weights, compactness.",
                "- `ordered_alias`, `position`, `end_order`.",
                "- `array_index`, `authority` on attestations.",
                "- `bridge_kind`, `op`, `op_sha`.",
                "- A chord term list or a chord `vector` field.",
                "",
                "## 9. Collections",
                "",
                "```text",
                "bary_memory          term / cm / chord nodes",
                "bary_attestations    one document per valid source row",
                "bary_meta            build metadata and stage state",
                "bary_quarantine      invalid source rows",
                "```",
                "",
            ]
        )

        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("\n".join(lines), encoding="utf-8")
        print(json.dumps({"ok": True, "output": str(output), "line": args.line}, indent=2))
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Source-file reading and row normalisation for S1."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterator, Sequence

from mm.ids import normalize_term

VALID_TENSION = {"+", "-", None}
REQUIRED_ROLES = ("cm1_terms", "bridge_terms", "cm2_terms")


class SourceIncompleteError(ValueError):
    """Raised when the last line looks like a partially written record."""


@dataclass(frozen=True)
class Source:
    path: Path
    data: bytes
    file_sha: str
    lines: tuple[bytes, ...]
    ends_with_newline: bool

    @property
    def source_rows(self) -> int:
        return len(self.lines)


@dataclass(frozen=True)
class NormalizedRow:
    source_line: int
    cm1_terms: tuple[str, ...]
    bridge_terms: tuple[str, ...]
    cm2_terms: tuple[str, ...]
    tension: dict[str, str | None]
    tension_status: str
    source_mb_id: str | None
    source_level: int | None
    author: str | None
    rationale: str | None
    grounding_probes: tuple[str, ...]
    # Idea provenance: the entity (person or model) this chord was discussed
    # with, when it is not the author's own thinking. ``None`` means the row is
    # the author's own thought.
    theory_of_mind: str | None = None
    # Set by ``iter_records``: the SHA-256 of the file this row came from, so
    # attestation ids keep per-file provenance across a multi-file snapshot.
    file_sha: str = ""


@dataclass(frozen=True)
class IngestIssue:
    source_line: int
    reason: str
    detail: str
    raw_line: str
    file_sha: str = ""


@dataclass(frozen=True)
class SourceRecord:
    source_line: int
    row: NormalizedRow | None
    issue: IngestIssue | None

    def _replace_file_sha(self, file_sha: str) -> "SourceRecord":
        """Stamp the originating file's hash onto the row or issue."""
        if self.row is not None:
            return replace(self, row=replace(self.row, file_sha=file_sha))
        if self.issue is not None:
            return replace(self, issue=replace(self.issue, file_sha=file_sha))
        return self


@dataclass(frozen=True)
class SourceScan:
    source: Source
    issues: tuple[IngestIssue, ...]
    source_rows: int
    # Every file in the snapshot, in read order (primary first, then overlays).
    files: tuple[Source, ...] = ()

    @property
    def valid_rows(self) -> int:
        return self.source_rows - len(self.issues)

    @property
    def source_paths(self) -> tuple[Path, ...]:
        return tuple(source.path for source in (self.files or (self.source,)))

    @property
    def snapshot_sha(self) -> str:
        """Combined hash of the snapshot used for stage currency checks.

        Falls back to the primary file's hash when no overlay contributes
        rows, so adding an empty overlay does not invalidate the build.
        """
        files = self.files or (self.source,)
        if all(len(source.lines) == 0 for source in files[1:]):
            return files[0].file_sha
        digest = hashlib.sha256()
        for source in files:
            digest.update(source.file_sha.encode("ascii"))
            digest.update(b"\0")
        return digest.hexdigest()


def read_source(path: str | Path) -> Source:
    source_path = Path(path)
    data = source_path.read_bytes()
    raw_lines = data.split(b"\n")
    if raw_lines and raw_lines[-1] == b"":
        raw_lines.pop()
    # JSONL uses LF; tolerate CRLF without treating the CR as part of the JSON.
    lines = tuple(
        line[:-1] if line.endswith(b"\r") else line for line in raw_lines
    )
    return Source(
        path=source_path,
        data=data,
        file_sha=hashlib.sha256(data).hexdigest(),
        lines=lines,
        ends_with_newline=data.endswith(b"\n"),
    )


def _issue(source_line: int, reason: str, detail: str, raw_line: str) -> SourceRecord:
    return SourceRecord(
        source_line=source_line,
        row=None,
        issue=IngestIssue(
            source_line=source_line,
            reason=reason,
            detail=detail,
            raw_line=raw_line,
        ),
    )


def _normalise_role(
    obj: dict[str, Any], role: str
) -> tuple[tuple[str, ...] | None, SourceRecord | None]:
    value = obj.get(role)
    if value is None:
        return None, _issue(-1, "empty_role", f"{role} is missing", "")
    if not isinstance(value, list):
        return None, _issue(-1, "bad_role_type", f"{role} is not a list", "")
    if not value:
        return None, _issue(-1, "empty_role", f"{role} is empty", "")

    normalised: list[str] = []
    for term in value:
        if not isinstance(term, str):
            return None, _issue(
                -1, "bad_term_type", f"{role} contains {type(term).__name__}", ""
            )
        norm = normalize_term(term)
        if not norm:
            return None, _issue(
                -1,
                "empty_after_normalisation",
                f"{role} contains a term that normalises to empty",
                "",
            )
        normalised.append(norm)

    # Sorted and deduplicated: CM identity is order-free.
    return tuple(sorted(set(normalised))), None


def _tension(
    obj: dict[str, Any],
) -> tuple[dict[str, str | None] | None, str, SourceRecord | None]:
    raw = obj.get("tension")
    if raw is None:
        return {"cm1": None, "cm2": None}, "missing_backfilled", None
    if not isinstance(raw, dict):
        return None, "", _issue(-1, "bad_tension", "tension is not an object", "")

    state: dict[str, str | None] = {}
    for axis in ("cm1", "cm2"):
        value = raw.get(axis)
        if value not in VALID_TENSION:
            return (
                None,
                "",
                _issue(-1, "bad_tension", f"tension.{axis} is invalid", ""),
            )
        state[axis] = value

    status = "explicit" if "cm1" in raw and "cm2" in raw else "missing_backfilled"
    return state, status, None


def _optional_string(
    obj: dict[str, Any], key: str
) -> tuple[str | None, SourceRecord | None]:
    value = obj.get(key)
    if value is None:
        return None, None
    if not isinstance(value, str):
        return None, _issue(-1, "bad_payload", f"{key} is not a string", "")
    return value, None


def parse_line(source_line: int, line: str) -> SourceRecord:
    """Parse one JSONL line into a normalised row or an ingest issue."""
    if not line.strip():
        return _issue(source_line, "blank_line", "line is empty", line)

    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        return _issue(source_line, "parse_error", str(exc), line)

    if not isinstance(obj, dict):
        return _issue(
            source_line, "not_object", f"line is {type(obj).__name__}", line
        )

    roles: dict[str, tuple[str, ...]] = {}
    for role in REQUIRED_ROLES:
        terms, problem = _normalise_role(obj, role)
        if problem is not None:
            return _issue(
                source_line,
                problem.issue.reason,
                problem.issue.detail,
                line,
            )
        assert terms is not None
        roles[role] = terms

    tension, tension_status, problem = _tension(obj)
    if problem is not None:
        return _issue(source_line, problem.issue.reason, problem.issue.detail, line)
    assert tension is not None

    source_mb_id = obj.get("source_mb_id")
    if source_mb_id is not None and not isinstance(source_mb_id, str):
        return _issue(
            source_line, "bad_provenance", "source_mb_id is not a string", line
        )

    source_level = obj.get("source_level")
    if source_level is not None and (
        not isinstance(source_level, int) or isinstance(source_level, bool)
    ):
        return _issue(
            source_line, "bad_provenance", "source_level is not an integer", line
        )

    author, problem = _optional_string(obj, "author")
    if problem is not None:
        return _issue(source_line, problem.issue.reason, problem.issue.detail, line)

    rationale, problem = _optional_string(obj, "rationale")
    if problem is not None:
        return _issue(source_line, problem.issue.reason, problem.issue.detail, line)

    probes_raw = obj.get("grounding_probes")
    if probes_raw is None:
        probes: tuple[str, ...] = ()
    elif isinstance(probes_raw, list) and all(
        isinstance(probe, str) for probe in probes_raw
    ):
        probes = tuple(probes_raw)
    else:
        return _issue(
            source_line,
            "bad_payload",
            "grounding_probes is not a list of strings",
            line,
        )

    tom_raw = obj.get("theory_of_mind")
    if tom_raw is None:
        theory_of_mind: str | None = None
    elif isinstance(tom_raw, str):
        # Trim and collapse whitespace, but keep case: entity names are labels.
        theory_of_mind = " ".join(tom_raw.split())
        if not theory_of_mind:
            return _issue(
                source_line,
                "bad_payload",
                "theory_of_mind is empty",
                line,
            )
    else:
        return _issue(
            source_line,
            "bad_payload",
            "theory_of_mind is not a string",
            line,
        )

    return SourceRecord(
        source_line=source_line,
        row=NormalizedRow(
            source_line=source_line,
            cm1_terms=roles["cm1_terms"],
            bridge_terms=roles["bridge_terms"],
            cm2_terms=roles["cm2_terms"],
            tension=tension,
            tension_status=tension_status,
            source_mb_id=source_mb_id,
            source_level=source_level,
            author=author,
            rationale=rationale,
            grounding_probes=probes,
            theory_of_mind=theory_of_mind,
        ),
        issue=None,
    )


def iter_records(source: Source) -> Iterator[SourceRecord]:
    for line_no, raw in enumerate(source.lines, start=1):
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            yield _issue(
                line_no,
                "decode_error",
                str(exc),
                raw.decode("utf-8", errors="replace"),
            )._replace_file_sha(source.file_sha)
            continue
        yield parse_line(line_no, line)._replace_file_sha(source.file_sha)


def _scan_one(source: Source) -> tuple[list[IngestIssue], int]:
    """Return the issues and row count for a single already-read file."""
    issues: list[IngestIssue] = []
    source_rows = 0
    last_record: SourceRecord | None = None

    for record in iter_records(source):
        source_rows += 1
        last_record = record
        if record.issue is not None:
            issues.append(record.issue)

    if (
        not source.ends_with_newline
        and last_record is not None
        and last_record.issue is not None
        and last_record.issue.reason in {"parse_error", "decode_error"}
    ):
        raise SourceIncompleteError(
            f"{source.path}: last line looks partially written; retry after the "
            "source file is complete"
        )
    return issues, source_rows


def scan_source(path: str | Path) -> SourceScan:
    """Read a single source file once and return its issues and counts."""
    return scan_sources([path])


def scan_sources(paths: Sequence[str | Path]) -> SourceScan:
    """Read the snapshot files (primary plus authored overlays) as one scan.

    Each record keeps the ``file_sha`` of the file it came from, so attestation
    ids stay unique per file even when line numbers repeat. The combined
    ``snapshot_sha`` drives stage currency.

    A final parse error on a file that does not end in a newline is treated as a
    partially written tail. The caller should retry after the writer finishes.
    """
    if not paths:
        raise ValueError("scan_sources needs at least one path")
    resolved: list[str | Path] = [paths[0]]
    for path in paths[1:]:
        # An absent overlay simply contributes nothing; the primary must exist.
        if Path(path).exists():
            resolved.append(path)
    files = tuple(read_source(path) for path in resolved)
    issues: list[IngestIssue] = []
    source_rows = 0
    for source in files:
        file_issues, file_rows = _scan_one(source)
        issues.extend(file_issues)
        source_rows += file_rows
    return SourceScan(
        source=files[0],
        issues=tuple(issues),
        source_rows=source_rows,
        files=files,
    )


def iter_scan(scan: SourceScan) -> Iterator[SourceRecord]:
    """Iterate every record in a multi-file snapshot."""
    for source in scan.files or (scan.source,):
        yield from iter_records(source)

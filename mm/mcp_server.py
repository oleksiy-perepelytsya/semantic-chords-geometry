"""ModelMemory MCP server.

Exposes the flat ModelMemory graph through three tools, modelled on the
BaryGraph MCP server: ``context_search`` for text queries, ``chord_search``
for finding chords near a supplied chord, and ``add_chord`` for appending a
model-authored chord to the overlay source file.  Terms and CMs live in the
centered 1024-d embedding space; chords live in the 4096-d tensor-sketch space
and are reached through their role CMs or by composing a sketch on the fly.

Transports:
  stdio (default) — MCP clients that spawn a local process:
      python3 -m mm.mcp_server

  streamable-http — HTTP MCP clients:
      python3 -m mm.mcp_server --transport streamable-http --port 8001

  sse (legacy HTTP):
      python3 -m mm.mcp_server --transport sse --port 8001
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import threading
from typing import Any

import anyio.to_thread
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from mm.authoring import (
    AuthoringError,
    append_authored_row,
    build_authored_row,
)
from mm.config import load_config
from mm.search import (
    ContextSearchService,
    validate_search_request,
)

_log = logging.getLogger(__name__)

_ALLOWED_HOSTS = ["localhost:*", "127.0.0.1:*"]
_ALLOWED_ORIGINS = ["http://localhost:*", "http://127.0.0.1:*"]
_public_host = os.environ.get("MCP_PUBLIC_HOST", "")
if _public_host:
    _ALLOWED_HOSTS.append(_public_host)
    _ALLOWED_ORIGINS.append(f"https://{_public_host}")

# MCP_PUBLIC=1 exposes a read-only surface (no add_chord), mirroring the
# BaryGraph MCP convention.  The local instance leaves it unset.
_PUBLIC = os.environ.get("MCP_PUBLIC", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

_INSTRUCTIONS_BASE = """ModelMemory is a flat semantic memory graph built from
model-generated triad candidates.  It has three node types:

  term   L15 — a normalised lexical item with a centered 1024-d vector.
  cm     L14 — a role set of one or more terms; its vector is their centroid.
  chord  L13 — a directed relation ``cm1 -> bridge -> cm2`` with tension
               labels, a 4096-d tensor sketch, and one or more attestations
               back to the source rows that proposed it.

Use ``context_search`` as the first call for meaning-based lookup.  Terms and
CMs are searched in the same centered 1024-d space.  Chord hits are mediated
by CM hits because a text query cannot be compared directly to a 4096-d chord
sketch.  Every returned chord carries its cm1/bridge/cm2 term lists and, by
default, its source attestations (author, rationale, grounding probes).

Use ``chord_search`` when you already have a chord's three role term lists and
want the nearest existing chords.  It embeds and centers the terms on the fly,
builds each CM centroid, composes the 4096-d tensor sketch exactly as the
ingest pipeline does, and runs ``$vectorSearch`` against the chord sketch
index.

Use ``random_chord`` to start open-ended exploration: it samples random chords
as starting coordinates, optionally with their nearest neighbours, and is the
seed tool for the same workflow BaryGraph's ``sample_metabary`` supports.
"""

_INSTRUCTIONS_ADD_CHORD = """
Use ``add_chord`` to contribute a new chord.  It validates the row with the
same parser the build uses and appends it to the authored overlay file; it does
not write to MongoDB.  The chord enters the graph on the next ``mm.update``,
which is a separate, explicit commit step.  Re-adding a chord that already
exists simply adds another attestation.  Set ``theory_of_mind`` to the person
or model the chord was discussed with when it is not the author's own
thinking; leave it unset for the author's own ideas.  It appears on the
attestation and as a sorted list on the chord.
"""

_INSTRUCTIONS_TAIL = """
Results are candidate coordinates for interpretation, not verified facts.
"""

_INSTRUCTIONS = _INSTRUCTIONS_BASE + (
    "" if _PUBLIC else _INSTRUCTIONS_ADD_CHORD
) + _INSTRUCTIONS_TAIL

mcp = FastMCP(
    "model-memory",
    instructions=_INSTRUCTIONS,
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=False,
        allowed_hosts=_ALLOWED_HOSTS,
        allowed_origins=_ALLOWED_ORIGINS,
    ),
)

_service: ContextSearchService | None = None
_service_lock = threading.Lock()
_config_path: str | None = os.environ.get("MODEL_MEMORY_CONFIG")


def _get_service() -> ContextSearchService:
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = ContextSearchService(load_config(_config_path))
    return _service


def _close_service() -> None:
    global _service
    if _service is not None:
        _service.close()
        _service = None


atexit.register(_close_service)


def _fmt(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


@mcp.tool()
async def context_search(
    query: str,
    doc_type: str = "any",
    top_k: int = 5,
    max_context: int = 3,
    include_attestations: bool = True,
) -> str:
    """Semantic search with the flat graph context expanded inline.

    The query is embedded with the build's qwen3 embedding model, centered by
    the stored ``mu``, and searched with ``$vectorSearch`` against the
    ``bary_vector_1024`` mongot index.  The response is a JSON array.

    doc_type:
      - "any"   rank terms and CMs together in the shared 1024-d space.
      - "term"  restrict primary hits to L15 term nodes.
      - "cm"    restrict primary hits to L14 CM nodes.
      - "chord" search CMs first, then return the chords whose cm1/bridge/cm2
                role matches those CM hits.  This is the text-to-chord path;
                chord sketches are 4096-d and are not queried with text vectors.

    top_k: number of primary hits to return (1-20).
    max_context: cap on related CMs/chords attached to each primary hit
      (1-20).  Each chord includes its full role structure.
    include_attestations: when true (default), include the source-row
      attestations attached to every returned chord.

    Term results contain ``text``, the CMs that contain the term, and sample
    chords reachable through those CMs.  CM results contain their term lists
    and chords.  Chord results contain cm1/bridge/cm2 term lists, tension,
    ``n_attest``, attestations, and, for ``doc_type="chord"``, the CM scores
    that made the chord a match.  Use this first for questions like "what is
    near this idea?" or "what relation links these terms?".
    """
    try:
        query, doc_type, top_k, max_context = validate_search_request(
            query, doc_type, top_k, max_context
        )
    except ValueError as exc:
        return _fmt({"status": "error", "message": str(exc)})

    try:
        results = await anyio.to_thread.run_sync(
            lambda: _get_service().search(
                query,
                doc_type=doc_type,
                top_k=top_k,
                max_context=max_context,
                include_attestations=include_attestations,
            )
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        _log.exception("context_search failed for query=%r", query)
        return _fmt(
            {
                "status": "error",
                "query": query,
                "message": f"{type(exc).__name__}: {exc}",
            }
        )
    return _fmt(results)


@mcp.tool()
async def chord_search(
    cm1_terms: str | list[str],
    bridge_terms: str | list[str],
    cm2_terms: str | list[str],
    top_k: int = 5,
    include_attestations: bool = True,
) -> str:
    """Find existing chords similar to a chord you supply.

    Supply the three role term lists of a candidate chord.  Each term is
    embedded with the build's qwen3 model and centered by the stored ``mu``
    (the S2 transform), each role is reduced to its L2-normalised term
    centroid (the S3 CM vector), and the three CM vectors are composed into a
    normalised 4096-d tensor sketch (the S4 chord vector).  The sketch is then
    searched with ``$vectorSearch`` against ``bary_sketch_4096`` so the
    nearest existing chord sketches are returned directly.

    cm1_terms, bridge_terms, cm2_terms: 1-20 terms per role; a bare string is
      accepted as a single-term list.  Terms are NFKC/casefold normalised and
      deduplicated, matching S1.
    top_k: number of chords to return (1-20).
    include_attestations: when true (default), include the source-row
      attestations attached to every returned chord.

    Each result is a chord with its cm1/bridge/cm2 term lists, tension,
    ``n_attest``, attestations, and a ``score`` (cosine similarity in sketch
    space; an identical chord scores ~1.0).  Returns an empty list when the
    sketch index has no chords.
    """
    try:
        results = await anyio.to_thread.run_sync(
            lambda: _get_service().search_chord(
                cm1_terms,
                bridge_terms,
                cm2_terms,
                top_k=top_k,
                include_attestations=include_attestations,
            )
        )
    except ValueError as exc:
        return _fmt({"status": "error", "message": str(exc)})
    except Exception as exc:  # pragma: no cover - environment dependent
        _log.exception(
            "chord_search failed for cm1=%r bridge=%r cm2=%r",
            cm1_terms,
            bridge_terms,
            cm2_terms,
        )
        return _fmt(
            {
                "status": "error",
                "message": f"{type(exc).__name__}: {exc}",
            }
        )
    return _fmt(results)


@mcp.tool()
async def random_chord(
    n: int = 1,
    include_attestations: bool = True,
    min_attest: int = 1,
    theory_of_mind: str | None = None,
    with_neighbours: bool = False,
    neighbours_k: int = 3,
) -> str:
    """Sample random chord seeds from the ModelMemory graph.

    The seed tool for open-ended exploration, the analog of BaryGraph's
    ``sample_metabary``.  Returns random L13 chords with their cm1/bridge/cm2
    term lists, tension, ``n_attest``, and ``theory_of_mind``.

    n: number of seeds to return (1-10).
    include_attestations: include the source attestations (author, rationale).
    min_attest: only sample chords with at least this many attestations
      (default 1; use 0 to include unattested chords, though none exist).
    theory_of_mind: only sample chords attributed to this entity (a person or
      model); omit for any.
    with_neighbours: also return the seed's nearest chords, computed from its
      stored sketch.  This is the analog of ``sample_metabary``'s parent.
    neighbours_k: number of neighbours per seed (1-10).

    Each seed carries its full role structure; each neighbour carries a
    sketch-space ``score``.  Use a seed as a starting coordinate, then ground
    and extend it with ``context_search`` / ``chord_search``.
    """
    try:
        results = await anyio.to_thread.run_sync(
            lambda: _get_service().random_chord(
                n=n,
                include_attestations=include_attestations,
                min_attest=min_attest,
                theory_of_mind=theory_of_mind,
                with_neighbours=with_neighbours,
                neighbours_k=neighbours_k,
            )
        )
    except ValueError as exc:
        return _fmt({"status": "error", "message": str(exc)})
    except Exception as exc:  # pragma: no cover - environment dependent
        _log.exception("random_chord failed")
        return _fmt(
            {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
        )
    return _fmt(results)


@mcp.tool()
async def search_relations(
    relation_id: str | None = None,
    cm1_terms: str | list[str] | None = None,
    bridge_terms: str | list[str] | None = None,
    cm2_terms: str | list[str] | None = None,
    tension: dict[str, str | None] | None = None,
    score_mode: str = "role_additive",
    tension_mode: str = "auto",
    execution: str = "auto",
    top_k: int = 10,
    include_attestations: bool = False,
    include_nonpositive: bool = False,
) -> str:
    """Exact v2 relation search with named scores and explicit tension.

    Supply either an existing ``relation_id`` or the three role term lists of a
    base chord.  ``score_mode`` is one of ``role_additive`` (primary),
    ``bridge_only``, ``tensor_product``, ``sketch_cosine``,
    ``tension_factor_product``, ``tension_sketch_cosine``.  ``tension_mode`` is
    ``auto``, ``ignore``, ``exact_state``, or ``compatible``.  Returns named
    component scores, the execution mode, geometry id, and score version.
    """
    try:
        result = await anyio.to_thread.run_sync(
            lambda: _get_service().search_relations(
                relation_id=relation_id,
                cm1_terms=cm1_terms,
                bridge_terms=bridge_terms,
                cm2_terms=cm2_terms,
                tension=tension,
                score_mode=score_mode,
                tension_mode=tension_mode,
                execution=execution,
                top_k=top_k,
                include_attestations=include_attestations,
                include_nonpositive=include_nonpositive,
            )
        )
    except ValueError as exc:
        return _fmt({"status": "error", "message": str(exc)})
    except Exception as exc:  # pragma: no cover - environment dependent
        _log.exception("search_relations failed")
        return _fmt({"status": "error", "message": f"{type(exc).__name__}: {exc}"})
    return _fmt(result)


@mcp.tool()
async def search_meta_chords(
    cm1_id: str,
    bridge_id: str,
    cm2_id: str,
    tension: dict[str, str | None] | None = None,
    score_mode: str = "role_additive",
    tension_mode: str = "auto",
    execution: str = "auto",
    top_k: int = 10,
    include_attestations: bool = False,
    include_nonpositive: bool = False,
) -> str:
    """Score meta-chords similar to a three-child query.

    Supply the three ordered child relation ids (each a chord or meta-chord)
    and an optional parent ``tension``.  Recursive ``role_additive`` scoring
    applies tension at every aligned relation level.
    """
    try:
        result = await anyio.to_thread.run_sync(
            lambda: _get_service().search_meta_chords(
                cm1_id,
                bridge_id,
                cm2_id,
                tension=tension,
                score_mode=score_mode,
                tension_mode=tension_mode,
                execution=execution,
                top_k=top_k,
                include_attestations=include_attestations,
                include_nonpositive=include_nonpositive,
            )
        )
    except ValueError as exc:
        return _fmt({"status": "error", "message": str(exc)})
    except Exception as exc:  # pragma: no cover - environment dependent
        _log.exception("search_meta_chords failed")
        return _fmt({"status": "error", "message": f"{type(exc).__name__}: {exc}"})
    return _fmt(result)


@mcp.tool()
async def get_relation(
    relation_id: str,
    expand_depth: int = 0,
    include_attestations: bool = False,
) -> str:
    """Return one relation (chord or meta-chord) by id."""
    try:
        result = await anyio.to_thread.run_sync(
            lambda: _get_service().get_relation(
                relation_id,
                expand_depth=expand_depth,
                include_attestations=include_attestations,
            )
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        return _fmt({"status": "error", "message": f"{type(exc).__name__}: {exc}"})
    return _fmt(result)


@mcp.tool()
async def relation_parents(
    relation_id: str,
    role: str | None = None,
    limit: int = 50,
) -> str:
    """Return meta-chords that reference ``relation_id`` in any (or one) role."""
    try:
        result = await anyio.to_thread.run_sync(
            lambda: _get_service().parents(
                relation_id, role=role, limit=limit
            )
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        return _fmt({"status": "error", "message": f"{type(exc).__name__}: {exc}"})
    return _fmt(result)


@mcp.tool()
async def expand_relation(
    relation_id: str,
    max_depth: int = 2,
    max_nodes: int = 200,
) -> str:
    """Bounded expansion of a relation's hierarchy references."""
    try:
        result = await anyio.to_thread.run_sync(
            lambda: _get_service().expand_relation(
                relation_id, max_depth=max_depth, max_nodes=max_nodes
            )
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        return _fmt({"status": "error", "message": f"{type(exc).__name__}: {exc}"})
    return _fmt(result)


async def add_chord(
    cm1_terms: str | list[str],
    bridge_terms: str | list[str],
    cm2_terms: str | list[str],
    author: str,
    rationale: str | None = None,
    tension: dict[str, str | None] | None = None,
    theory_of_mind: str | None = None,
) -> str:
    """Append a model-authored chord to the overlay source file.

    The row is validated with the same parser the build uses (NFKC/casefold
    normalisation, sorted/deduplicated roles, tension validation) and appended
    to the authored overlay JSONL under a file lock.  Nothing is written to
    MongoDB: the chord enters the graph on the next ``mm.update``, which is a
    separate commit step.

    cm1_terms, bridge_terms, cm2_terms: the three role term lists; a bare
      string is accepted as a single-term list.
    author: the proposing model, e.g. "claude-opus-4.5".
    rationale: why the adjacency is productive (recommended).
    tension: {"cm1": "+"|"-"|null, "cm2": "+"|"-"|null}; omit for both null.
    theory_of_mind: the entity (a person or another model) this chord came
      from a conversation with, e.g. "Alice" or "gpt-6".  Omit it when the
      chord is the author's own thinking.  This labels idea provenance, not
      BaryGraph lineage.

    Returns the derived chord/cm/term ids, the overlay path and line, whether
    an identical row already existed, and the chord's current attestation count
    if it is already in the graph.  Run ``mm.update`` to commit.
    """
    try:
        row = await anyio.to_thread.run_sync(
            lambda: build_authored_row(
                cm1_terms=cm1_terms,
                bridge_terms=bridge_terms,
                cm2_terms=cm2_terms,
                author=author,
                rationale=rationale,
                tension=tension,
                theory_of_mind=theory_of_mind,
            )
        )
    except AuthoringError as exc:
        return _fmt({"status": "error", "message": str(exc)})

    try:
        appended = await anyio.to_thread.run_sync(
            lambda: append_authored_row(load_config(), row)
        )
    except Exception as exc:  # pragma: no cover - filesystem dependent
        _log.exception("add_chord failed to append authored row")
        return _fmt(
            {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
        )

    in_graph: int | None = None
    try:
        doc = await anyio.to_thread.run_sync(
            lambda: _get_service().nodes.find_one(
                {"_id": appended["ids"]["chord"]}, {"n_attest": 1}
            )
        )
        if doc is not None:
            in_graph = int(doc.get("n_attest", 0))
    except Exception:  # pragma: no cover - graph lookup is best effort
        _log.warning("add_chord could not check the graph for the new chord")

    return _fmt(
        {
            "status": "ok",
            "authored_path": appended["authored_path"],
            "line": appended["line"],
            "duplicate": appended["duplicate"],
            "row": appended["row"],
            "ids": appended["ids"],
            "in_graph_attestations": in_graph,
            "next_step": (
                "run `python3 -m mm.update` to commit the chord to the graph"
            ),
        }
    )


# add_chord writes to the authored overlay, so it is not exposed on a public
# read-only surface (MCP_PUBLIC=1).  The local instance registers it.
if not _PUBLIC:
    mcp.add_tool(add_chord)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="ModelMemory MCP server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
        help="stdio (default), sse (legacy HTTP), or streamable-http.",
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1)."
    )
    parser.add_argument(
        "--port", type=int, default=8001, help="HTTP port (default: 8001)."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Build config JSON to serve (e.g. config/mm-v2.json). "
        "Defaults to MODEL_MEMORY_CONFIG or config/flat-v1.json.",
    )
    args = parser.parse_args()

    if args.config:
        _config_path = args.config

    if args.transport in ("sse", "streamable-http"):
        import uvicorn

        app = (
            mcp.sse_app()
            if args.transport == "sse"
            else mcp.streamable_http_app()
        )
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        mcp.run()

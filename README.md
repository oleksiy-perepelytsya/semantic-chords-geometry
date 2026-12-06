# ModelMemory build

Flat graph build for L15 terms, L14 CMs, and L13 chords. MBs are deferred.

## One-command update

The source corpus is treated as a full snapshot and can be updated repeatedly:

```bash
python3 -m mm.update --dry-run
python3 -m mm.update
```

`mm.update` runs the full chain:

1. S0 — ensure collections and build metadata.
2. S1 — scan, normalise, quarantine, and record source metadata.
3. S2 — embed unique terms and write L15 term nodes.
4. S3 — build L14 CM nodes from sorted term sets and term vectors.
5. S4 — build L13 chord nodes, attestations, and `n_attest`.

When the source hash changes, S1 marks S2–S4 stale. S2 resumes from its
embedding cache, so a rerun does not re-embed terms that are already cached.
S3 and S4 are deterministic and idempotent; a warm run reports
`up_to_date: true` and writes nothing.

The default source and embedding settings are in `config/flat-v1.json`.
Override the source with `--source /path/to/candidates.jsonl`. Use `--force`
to replace a build document created with a different `config_sha` and to
rebuild stages even when they are current.

Build stages connect with a 120 s socket timeout (`mm.db.BUILD_TIMEOUT_MS`) and
retry idempotent batch writes on transient `PyMongoError`s, because writing
vector-bearing batches while mongot indexes them can stall longer than the 5 s
default. Captured `mm.update` output (stdout plus any retry notices on stderr)
is the durable run record.

### Authored overlay

The snapshot is the primary source plus an optional authored overlay, read in
that order:

```json
"source": {
  "default_path": "/home/alex/Projects/bary-memory/candidates.jsonl",
  "path_env": "MODEL_MEMORY_SOURCE",
  "authored_path": "data/authored.jsonl",
  "authored_path_env": "MODEL_MEMORY_AUTHORED"
}
```

`add_chord` appends canonical rows to `data/authored.jsonl`; override the path
with `--authored` or `MODEL_MEMORY_AUTHORED`. Relative paths resolve against
the project root. Each file keeps its own SHA-256, so attestation ids stay
unique even when line numbers repeat, and the combined `snapshot_sha` drives
stage currency. An empty or absent overlay leaves the primary hash unchanged,
so it does not invalidate the build.

The graph is a materialised view of this snapshot: S4 deletes any chord not
present in the snapshot files, so chords must be added through the source and
committed with `mm.update`, never written to Mongo directly.

## S2 embeddings

- Model: `qwen3-embedding:0.6b`, 1024 dimensions, via Ollama at
  `http://127.0.0.1:11435`.
- Cache: `cache/term_embeddings.sqlite`, keyed by
  `sha256(model + "\0" + normalized_term)`, storing float32 vectors.
- Vectors are L2-normalised model output. S2 computes `mu` across the current
  unique terms, then stores `normalize(raw - mu)` on each term node.
- `mu` and `mu_sha` are stored in `bary_meta.embedding`.
- Term nodes are `node_type: "term"`, `level: 15`, with `text`, `norm`, and a
  subtype-9 BSON `vector`.

Embedding the full corpus is CPU-bound and may take a long time on this host.
S2 writes each completed batch to the cache, so it is safe to stop and rerun.

Monitor a long run:

```bash
tmux attach -t mm-s2
# or
tail -f logs/s2.log
```

## S3 CM nodes

- One CM per unique sorted normalised term set across the `cm1`, `bridge`, and
  `cm2` roles.
- CM documents store `node_type: "cm"`, `level: 14`, `ns: "authored"`, the
  sorted term IDs, and the L2-normalised unweighted mean of the term vectors.
- CM identity is order-free: reordering source terms does not change `_id` or
  the vector.
- Current snapshot: 36,234 CM nodes.

## S4 chords and attestations

- One chord per `(cm1, bridge, cm2, [tension.cm1, tension.cm2])`. Role order is
  semantic and is not sorted.
- The chord sketch is a three-way CountSketch tensor sketch with `m=4096` and
  independent seeds `17, 29, 43`. It is L2-normalised and stored as a subtype-9
  4096-d `sketch`; no dense `d³` tensor is allocated.
- Tension is part of chord identity but not part of the stored sketch in this
  phase.
- `bary_attestations` holds one document per valid source row. Payload fields
  such as `author`, `rationale`, and `grounding_probes` are retrievable but are
  not part of `att_id`.
- `n_attest` is recomputed for every chord by aggregating attestations, using
  `$set` so reruns are idempotent.
- Current snapshot (file hash `72daa4eb…`): 12,349 chords, 12,253 structures
  ignoring tension, and 12,410 attestations.

## S5 indexes, validation, and report

S5 is separate from `mm.update` because vector-index builds are long and are
only needed after the data stages have finished.

```bash
python3 -m mm.s5_indexes --dry-run
python3 -m mm.s5_indexes
```

It creates the standard indexes, then the two vector indexes one at a time and
waits for `READY`:

```text
bary_vector_1024   path: vector   1024-d  cosine  scalar quantization
bary_sketch_4096   path: sketch   4096-d  cosine  scalar quantization
```

Both vector indexes use filter fields `node_type` and `level`. After the
indexes are ready, S5 runs the count, referential-integrity, vector, identity,
forbidden-field, exact-lookup, and `$vectorSearch` self-hit checks, then writes:

```text
reports/build-report.md
reports/build-report.json
```

Useful options:

```bash
python3 -m mm.s5_indexes --validate-only   # no index changes
python3 -m mm.s5_indexes --skip-vector     # standard indexes only
python3 -m mm.s5_indexes --wait-seconds N  # index readiness timeout
python3 -m mm.s5_indexes --force           # drop and recreate indexes
```

Regenerate the object examples from the live documents after S4:

```bash
python3 scripts/regen_examples.py
```

Current build: both vector indexes are `READY`/queryable, all validation
checks pass, and the `$vectorSearch` self-hits rank 1 for the sampled CM and
chord. The full S5 run took about 475 s including both index builds; see
`reports/build-report.md` for the current counts, vector statistics, index
status, and validation details.

## MCP server

`mm.mcp_server` exposes the flat graph through FastMCP, modelled on the
BaryGraph MCP server. The read-only tool set is `context_search`,
`chord_search`, and `random_chord`; `add_chord` is added on the local
instance only.

```bash
python3 -m mm.mcp_server
python3 -m mm.mcp_server --transport streamable-http --host 127.0.0.1 --port 8001
python3 -m mm.mcp_server --transport sse --host 127.0.0.1 --port 8001
```

stdio is the default, so an MCP client can spawn the process directly.
streamable-http serves the MCP endpoint at `/mcp`; sse serves `/sse`.

For a detached background server, use the control script:

```bash
scripts/mcp_server_ctl.sh start
scripts/mcp_server_ctl.sh status
scripts/mcp_server_ctl.sh logs
scripts/mcp_server_ctl.sh restart
scripts/mcp_server_ctl.sh stop
```

It writes `logs/mcp_server.log` and `cache/mcp_server.pid` and runs
streamable-http on `http://127.0.0.1:8001/mcp`.

### Public endpoint (shared BaryGraph domain)

The BaryGraph ngrok domain fronts `barygraph-web` (`transwell/app.py`, :8090),
which reverse-proxies MCP prefixes. ModelMemory is exposed on the same domain
under its own path, so no second tunnel is needed:

```text
BaryGraph   https://prancing-dry-malformed.ngrok-free.dev/mcp
ModelMemory https://prancing-dry-malformed.ngrok-free.dev/model-memory/mcp
```

Routing (longest prefix wins, prefix is stripped):

| Public prefix | Target | Notes |
| --- | --- | --- |
| `/mcp` | `http://127.0.0.1:8000/mcp` | BaryGraph MCP |
| `/model-memory/mcp` | `http://127.0.0.1:8002/mcp` | ModelMemory MCP |

The public ModelMemory instance runs with `MCP_PUBLIC=1`, which registers only
the read-only tools (`context_search`, `chord_search`, `random_chord`);
`add_chord` is not
available there. The local instance on `:8001` leaves `MCP_PUBLIC` unset and
keeps `add_chord`.

Deployment is two user services:

```bash
systemctl --user status  model-memory-mcp-public.service   # :8002, MCP_PUBLIC=1
systemctl --user restart barygraph-web.service             # router on :8090
```

`barygraph-web.service` carries the route via
`MM_MCP_PREFIX=/model-memory/mcp`, `MM_MCP_PROXY_TARGET=http://127.0.0.1:8002`,
`MM_MCP_TARGET_PATH=/mcp`. The local full-tool instance on `:8001` is still
managed by `scripts/mcp_server_ctl.sh`; point the router's
`MM_MCP_PROXY_TARGET` at `:8001` instead if you want the public path to expose
`add_chord` too.

`context_search` embeds the query with the build's `qwen3-embedding:0.6b`
model, applies the same stored-`mu` centering used in S2, and runs
`$vectorSearch` against `bary_vector_1024`. Terms and CMs share that space.
Chords are 4096-d tensor sketches, so a text query cannot be compared to a
chord directly: `doc_type="chord"` searches CMs first, then ranks the chords
whose `cm1`/`bridge`/`cm2` roles match those CM hits.

Parameters:

```text
query                required search text (max 512 chars)
doc_type             any | term | cm | chord   (default: any)
top_k                primary hits, 1-20        (default: 5)
max_context          related CMs/chords per hit, 1-20 (default: 3)
include_attestations include source-row attestations on chords (default: true)
```

The result is a JSON string containing a list. Each hit is expanded inline:

- `term` — `text`, the CMs containing it, and sample chords through those CMs.
- `cm` — the CM's term list and its chords.
- `chord` — `cm1`/`bridge`/`cm2` term lists, `tension`, `n_attest`,
  `theory_of_mind` (sorted list of entities the chord was discussed with), and
  attestations (`author`, `rationale`, `grounding_probes`, `theory_of_mind`,
  source line).

`chord_search` is the direct chord-to-chord path. Give it the three role term
lists of a chord you are considering; it embeds and centers each term (S2),
reduces each role to its L2-normalised term centroid (S3 CM vector), composes
the 4096-d tensor sketch exactly as S4 does, and runs `$vectorSearch` against
`bary_sketch_4096`. It returns the nearest existing chords with their role term
lists, `tension`, `n_attest`, attestations, and a sketch-space `score` (an
identical chord scores ~1.0).

Parameters:

```text
cm1_terms            terms of the first role; a string or a list of strings
bridge_terms         terms of the bridge role
cm2_terms            terms of the second role
top_k                chords to return, 1-20  (default: 5)
include_attestations include source-row attestations on chords (default: true)
```

Each role is normalised with the S1 rules (NFKC, casefold, trim, collapse
whitespace, sorted, deduplicated) and capped at 20 unique terms per role and 60
unique terms per chord.

`random_chord` is the seed tool for open-ended exploration, the ModelMemory
analog of BaryGraph's `sample_metabary`. It samples random L13 chords and
returns their `cm1`/`bridge`/`cm2` term lists, `tension`, `n_attest`,
`theory_of_mind`, and (by default) attestations. With `with_neighbours` it also
returns the seed's nearest chords, computed from the chord's own stored sketch
(no embedding needed).

```text
n                    seeds to return, 1-10  (default: 1)
include_attestations include source-row attestations (default: true)
min_attest           minimum n_attest to sample (default: 1)
theory_of_mind       only sample chords attributed to this entity; omit for any
with_neighbours      also return the seed's nearest chords (default: false)
neighbours_k         neighbours per seed, 1-10  (default: 3)
```

`add_chord` contributes a new chord. It validates the row with the same parser
the build uses and appends it to the authored overlay file; it never writes to
MongoDB. The chord enters the graph on the next `mm.update`, which is a
separate commit step:

```text
cm1_terms, bridge_terms, cm2_terms  the three role term lists (string or list)
author                              proposing model, e.g. "claude-opus-4.5"
rationale                           optional, recommended
tension                             optional {"cm1": "+"|"-"|null, "cm2": ...}
theory_of_mind                      optional entity the chord was discussed with
```

It returns the derived chord/CM/term ids, the overlay path and line, whether an
identical row already existed, and the chord's current attestation count if it
is already in the graph. Re-adding the same chord from another author just adds
another attestation, which is the intended "many models propose the same
relation" behaviour.

#### `theory_of_mind`

`theory_of_mind` is idea provenance, not BaryGraph lineage. It names the entity
(a person or another model) a chord came from a conversation with, so a chord
based on someone else's thinking can be told apart from the author's own:

```json
{"cm1_terms": ["..."], "bridge_terms": ["..."], "cm2_terms": ["..."],
 "author": "claude-opus-4.5", "theory_of_mind": "Alice"}
```

Omit it when the chord is the author's own thinking (`null`). The value is
trimmed and whitespace-collapsed but case-preserving. It is stored on the
attestation (per proposal) and aggregated onto the chord node as a sorted,
deduplicated list, so a chord attested by several conversations carries all of
them. Search results expose it on both the chord and its attestations. Rows
differing only in `theory_of_mind` are distinct attestations.

Example MCP registration:

```json
{
  "mcp": {
    "model-memory": {
      "type": "local",
      "command": ["python3", "-m", "mm.mcp_server"],
      "environment": {
        "PYTHONPATH": "/home/alex/Projects/model-memory-plan/model-memory"
      }
    }
  }
}
```

If your OpenCode config nests local servers under `mcp.servers`, place the
same `model-memory` object there.

## Database

The existing BaryGraph Mongo instance is used with a separate database:

```text
mongodb://localhost:27117/?directConnection=true
model_memory
```

Collections:

```text
bary_memory          nodes: level 15 term, 14 CM, 13 chord; future MB
bary_attestations    one document per valid source row
bary_meta            build metadata and stage status
bary_quarantine      invalid source rows
```

The build refuses to write to `barygraph_poc`.

## Individual stages

```bash
python3 -m mm.s0_bootstrap
python3 -m mm.s1_ingest
python3 -m mm.s2_terms --dry-run
python3 -m mm.s2_terms
python3 -m mm.s3_cm --dry-run
python3 -m mm.s3_cm
python3 -m mm.s4_chords --dry-run
python3 -m mm.s4_chords
python3 -m mm.s5_indexes --dry-run
python3 -m mm.s5_indexes
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

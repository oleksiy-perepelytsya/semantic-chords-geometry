# ModelMemory object structure — chords and meta-chords

Reference for the documents stored in MongoDB (`model_memory`), written from the
current code. Covers the **base L13 chord** (both the original `flat-v1` shape
and the `mm-v2` shape) and the recursive **L12 meta-chord**, plus the adjacent
term/CM/attestation documents they reference.

Collections (`config/*.json → mongo.collections`):

| Collection | Contents |
|---|---|
| `bary_memory` | term, cm, chord, meta_chord nodes |
| `bary_attestations` | provenance rows (one per proposal) |
| `bary_meta` | the single build document (`_id: "build"`) |
| `bary_quarantine` | rejected source rows |

Notation: `Binary` means BSON binary subtype 9 (`FLOAT32`) vector. `sha256:…`
means a content id (`sha256(namespace + NUL + canonical_json(payload))`).
`+ / - / null` are the three tension states (see §7).

---

## 1. Node types and levels

| `node_type` | Level | Meaning |
|---|---:|---|
| `term` | 15 | a normalised lexical item |
| `cm` | 14 | a role set of terms (centroid vector) |
| `chord` | 13 | `cm1 → bridge → cm2` base relation (depth 0) |
| `meta_chord` | 13 − depth | ordered three-relation composition (depth ≥ 1) |

`level = 13 − depth`. A base chord is depth 0 / level 13; a meta-chord over
three base chords is depth 1 / level 12; the maximum published depth is 12
(level 1). `mb` remains a reserved legacy type, never published in this release.

---

## 2. Base chord (L13) — `flat-v1`

The original flat build, as produced by S4 without an mm-v2 config.

| Field | Type | Written | Meaning |
|---|---|---|---|
| `_id` | string | — | `chord_id = H("chord", [cm1, bridge, cm2, [t1, t2]])` |
| `node_type` | `"chord"` | insert | discriminator |
| `level` | `13` | insert | fixed level for base chords |
| `cm1` | id | insert | CM id of the first role |
| `bridge` | id | insert | CM id of the bridge role |
| `cm2` | id | insert | CM id of the third role |
| `tension` | `{cm1, cm2}` | insert | each `+`, `-`, or `null` |
| `sketch` | Binary | set | 4096-d **unit** TensorSketch of `(cm1, bridge, cm2)` |
| `theory_of_mind` | string[] | set | sorted union of attestation attributions |
| `n_attest` | int | set | number of attestations for this chord |

Roles are **ordered** and never sorted. Identity binds the order and both
tensions; term order within a role does not (roles are sorted/deduplicated
upstream).

---

## 3. Base chord (L13) — `mm-v2`

With an mm-v2 config, S4 additionally writes the raw/norm/unit split, the
tension-aware channel, and the relation metadata. `flat-v1` rows are upgraded to
this shape by `mm.migrate_v2` (see §8).

| Field | Type | Written | Meaning |
|---|---|---|---|
| `_id` | string | — | same `chord_id` as §2 (identities unchanged) |
| `node_type` | `"chord"` | insert | discriminator |
| `level` | `13` | insert | fixed level |
| `cm1`, `bridge`, `cm2` | id | insert | ordered CM references |
| `tension` | `{cm1, cm2}` | insert | `+ / - / null` |
| `depth` | `0` | set | base chords are depth 0 |
| `shape_id` | string | set | `base_shape_id = H("relation-shape","chord")`; isolates tensor spaces |
| `geometry_id` | string | set | generation id (embedding fingerprint + μ + all four sketch profiles) |
| `tension_key` | string | set | derived filter key, e.g. `"m,p"` (§7) |
| `theory_of_mind` | string[] | set | as §2 |
| `n_attest` | int | set | as §2 |
| `sketch_profile` | `"tensor3-cm1024-v1"` | set | baseline channel profile |
| `sketch_raw` | Binary | set | un-normalised float32 parent sketch |
| `sketch_norm` | float | set | float64 L2 norm of `sketch_raw` |
| `sketch` | Binary | set | float32 **unit** baseline sketch (indexed) |
| `vector_status` | `"ready"`\|`"unavailable"` | set | baseline channel availability |
| `tension_sketch_profile` | `"tensor5-cm1024-tau4-v1"` | set | tension-aware channel profile |
| `sketch_tension_norm` | float | set | float64 norm of the tension-aware channel |
| `sketch_tension` | Binary | set | float32 **unit** tension-aware sketch (indexed) |
| `tension_vector_status` | `"ready"`\|`"unavailable"` | set | tension channel availability |

Notes:
- `sketch` is **baseline only**; `sketch_tension` additionally encodes both
  tension axes via lifted `φ` factors. A tension-only change moves
  `sketch_tension` but not `sketch`.
- A degenerate channel omits its `sketch*` fields and records
  `vector_status_reason` / `tension_vector_status_reason`
  (e.g. `zero_sketch_norm`, `nonfinite_sketch`). No zero vector is fabricated.
- `sketch_raw` is diagnostic/arithmetic only and is never indexed.

---

## 4. Meta-chord (L12) — `mm-v2` only

An ordered composition of three **child relations** (each a chord or a
meta-chord) plus the parent's own two tension labels. Produced by
`mm.meta_ingest` (legacy adapter or canonical input).

| Field | Type | Meaning |
|---|---|---|
| `_id` | string | `meta_chord_id = H("meta-chord", ["ordered3-v1", cm1, bridge, cm2, [t1, t2]])` |
| `node_type` | `"meta_chord"` | discriminator |
| `composition` | `"ordered3-v1"` | structural version of the ordered-three meaning |
| `depth` | int | `1 + max(depth(child))` across all three roles |
| `level` | int | `13 − depth` (12 at depth 1) |
| `shape_id` | string | `H("relation-shape", ["ordered3-v1", s1, s2, s3])` from child `shape_id`s |
| `geometry_id` | string | generation id; must match the children's generation |
| `cm1`, `bridge`, `cm2` | id | **ordered child relation** ids (chord or meta-chord) |
| `tension` | `{cm1, cm2}` | parent's own labels (`+ / - / null`) |
| `tension_key` | string | derived filter key (§7) |
| `n_attest` | int | attestation count for this relation |
| `theory_of_mind` | string[] | sorted union of this relation's attestations |
| `sketch_profile` | `"tensor3-child4096-v1"` | baseline channel profile |
| `sketch_raw` | Binary | un-normalised float32 parent sketch |
| `sketch_norm` | float | float64 norm |
| `sketch` | Binary | float32 **unit** baseline sketch (from child `sketch` units) |
| `vector_status` | `"ready"`\|`"unavailable"` | baseline availability |
| `tension_sketch_profile` | `"tensor5-child4096-tau4-v1"` | tension-aware profile |
| `sketch_tension_norm` | float | float64 norm |
| `sketch_tension` | Binary | float32 **unit** tension-aware sketch (from child `sketch_tension` units) |
| `tension_vector_status` | `"ready"`\|`"unavailable"` | tension availability |

Notes:
- `cm1/bridge/cm2` reference **relations**, not CMs (unlike a base chord). They
  are the authoritative hierarchy edges; there is no separate edge collection.
- Repeated child ids across roles are allowed and role-distinct; that is not a
  cycle. A parent becoming its own descendant is rejected (`cycle`).
- If any child lacks a channel's vector, the parent's matching channel is
  `unavailable` (a channel is never substituted from the other).
- `source_level` never sets `level`; `level` is always computed from `depth`.

---

## 5. Adjacent nodes

### Term (L15) — `bary_memory`

| Field | Type | Meaning |
|---|---|---|
| `_id` | id | `term_id = H("term", norm)` |
| `node_type` | `"term"` | |
| `level` | `15` | |
| `text`, `norm` | string | the normalised term (identical) |
| `vector` | Binary | 1024-d centered unit embedding |
| `geometry_id`, `vector_status` | | added by mm-v2 / migration |

### CM (L14) — `bary_memory`

| Field | Type | Meaning |
|---|---|---|
| `_id` | id | `cm_id = H("cm", sorted(normalized_terms))` |
| `node_type` | `"cm"` | |
| `level` | `14` | |
| `ns` | `"authored"` | namespace tag |
| `terms` | id[] | sorted `term_id`s |
| `vector` | Binary | 1024-d unit centroid of the term vectors |
| `geometry_id`, `vector_status` | | added by mm-v2 / migration |

### Attestation (base) — `bary_attestations`

| Field | Type | Meaning |
|---|---|---|
| `_id` | id | `H("att", [file_sha, source_line, cm1, bridge, cm2, [t1,t2], tension_status, source_mb_id, source_level])` |
| `object_id`, `object_type` | id, `"chord"` | typed target |
| `chord` | id | legacy target field (retained) |
| `file_sha` | string | SHA-256 of the source file |
| `source_line` | int | 1-based physical line |
| `source_mb_id`, `source_level` | string\|null, int\|null | legacy provenance |
| `tension_status` | `"explicit"`\|`"missing_backfilled"` | how the tension was obtained |
| `author`, `rationale` | string\|null | payload |
| `grounding_probes` | string[] | payload |
| `theory_of_mind` | string\|null | idea provenance (not BaryGraph lineage) |
| `independence` | `{class, basis}` | payload |

### Attestation (meta) — `bary_attestations`

| Field | Type | Meaning |
|---|---|---|
| `_id` | id | `H("att-meta", [file_sha, source_line, meta_chord, tension_status])` |
| `object_id`, `object_type` | id, `"meta_chord"` | typed target (no `chord` field) |
| `file_sha`, `source_line`, `tension_status` | | as base |
| `author`, `rationale`, `grounding_probes`, `theory_of_mind` | | payload |
| `source_run_id`, `source_cycle` | string\|null, int\|null | generator run/cycle |
| `prompt_version`, `prompt_revision` | string\|null | prompt provenance |
| `source_row` | object | original canonical references |

---

## 6. Sketch profiles

| Channel | Profile | Factors | Output | Seeds |
|---|---|---|---:|---|
| base baseline | `tensor3-cm1024-v1` | 1024,1024,1024 | 4096 | 17,29,43 |
| base tension | `tensor5-cm1024-tau4-v1` | 1024,1024,1024,4,4 | 4096 | 211,223,227,229,233 |
| meta baseline | `tensor3-child4096-v1` | 4096,4096,4096 | 4096 | 101,103,107 |
| meta tension | `tensor5-child4096-tau4-v1` | 4096,4096,4096,4,4 | 4096 | 307,311,313,317,331 |

Output dimension `m = 4096`; all vectors are stored float32 and normalised to
unit length. Comparisons only ever happen within one `shape_id` **and** one
`geometry_id`.

---

## 7. Tension model and `tension_key`

Each relation carries two independent axis states, `cm1` and `cm2`, each
`"+"`, `"-"`, or `null` (unspecified). Null is a distinct state, not zero.

`tension_key` is a derived, index-only string encoding the two labels in
`cm1,cm2` order:

| state | char |
|---|---|
| `+` | `p` |
| `-` | `m` |
| `null` | `u` |

Examples: `(+,+) → "p,p"`, `(-,+) → "m,p"`, `(null,null) → "u,u"`. The key is
never an identity input; the stored `tension` object is authoritative.

The tension-aware channel lifts each state to a unit vector in R⁴
(`τ(±)=(1,0)/(0,1)`, `τ(null)=(1/√2,1/√2)`, `φ=τ⊗τ`) so that
`φ(x)·φ(y)` equals the per-axis compatibility table exactly.

---

## 8. Identity recipes

```
term_id  = H("term", norm)
cm_id    = H("cm", sorted(normalized_terms))
chord_id = H("chord", [cm1, bridge, cm2, [t1, t2]])

meta_chord_id  = H("meta-chord", ["ordered3-v1", cm1, bridge, cm2, [t1, t2]])
base_shape_id  = H("relation-shape", "chord")
meta_shape_id  = H("relation-shape", ["ordered3-v1", s1, s2, s3])
```

where `H(ns, x) = "sha256:" + sha256(utf8(ns) + NUL + canonical_json(x))` and
`canonical_json` uses `sort_keys=True`, `separators=(",",":")`,
`ensure_ascii=False`. Content identities are stable across re-embedding,
re-indexing, search-weight changes, and vector-operator changes that leave the
stored relationship unchanged. Payload (author, rationale, probes,
theory-of-mind) never affects identity.

---

## 9. Flat → mm-v2 migration

`mm.migrate_v2` upgrades existing `flat-v1` base chords in place, without
deleting anything or changing any `_id`:

- adds `depth=0`, `shape_id=base_shape_id`, `geometry_id`, `tension_key`;
- recovers `sketch_raw`/`sketch_norm` from the retained CM vectors and validates
  the existing `sketch` against the recomputed unit (≤ `1e-5`);
- computes and adds the tension-aware channel;
- adds `geometry_id`/`vector_status` to terms and CMs;
- flips the build document to `mm-v2` and records `geometry_id` and profile
  fingerprints — **only after** a complete pass.

After migration, the `flat-v1` config fails closed against the mm-v2 graph; use
`--config config/mm-v2.json` (or `MODEL_MEMORY_CONFIG`).

---

## 10. Worked examples

Base chord (mm-v2):

```json
{
  "_id": "sha256:9458…",
  "node_type": "chord",
  "level": 13,
  "cm1": "sha256:15bc…", "bridge": "sha256:8669…", "cm2": "sha256:b626…",
  "tension": {"cm1": "+", "cm2": "+"},
  "depth": 0,
  "shape_id": "sha256:7484fa0c…",
  "geometry_id": "sha256:7a84440d…",
  "tension_key": "p,p",
  "n_attest": 1,
  "theory_of_mind": ["alex"],
  "sketch_profile": "tensor3-cm1024-v1",
  "sketch_raw": "<Binary 4096>",
  "sketch_norm": 1.031,
  "sketch": "<Binary 4096>",
  "vector_status": "ready",
  "tension_sketch_profile": "tensor5-cm1024-tau4-v1",
  "sketch_tension_norm": 1.012,
  "sketch_tension": "<Binary 4096>",
  "tension_vector_status": "ready"
}
```

Meta-chord (depth 1, from three base children):

```json
{
  "_id": "sha256:32499e72…",
  "node_type": "meta_chord",
  "composition": "ordered3-v1",
  "depth": 1,
  "level": 12,
  "shape_id": "sha256:aed0d6d8…",
  "geometry_id": "sha256:7a84440d…",
  "cm1": "sha256:5c6d…", "bridge": "sha256:cc3b…", "cm2": "sha256:f93e…",
  "tension": {"cm1": "-", "cm2": "+"},
  "tension_key": "m,p",
  "n_attest": 1,
  "theory_of_mind": [],
  "sketch_profile": "tensor3-child4096-v1",
  "sketch_raw": "<Binary 4096>",
  "sketch_norm": 1.004,
  "sketch": "<Binary 4096>",
  "vector_status": "ready",
  "tension_sketch_profile": "tensor5-child4096-tau4-v1",
  "sketch_tension_norm": 1.019,
  "sketch_tension": "<Binary 4096>",
  "tension_vector_status": "ready"
}
```

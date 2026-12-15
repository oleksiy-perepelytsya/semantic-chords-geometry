# ModelMemory flat build report

Generated: 2026-12-15T10:01:41.585786+00:00
Database: `model_memory`
Source: `/home/alex/Projects/bary-memory/candidates.jsonl`
Source SHA-256: `eced69ae48cbc6da0056e5c08c44564fa35693ba10b58d173a6c29ee07c8ffcd`
  - `/home/alex/Projects/bary-memory/candidates.jsonl` (41312 rows, `b838e5d8a4d0a28a5e58323299c91696ae2759cc58eece0bafa5c19dbdc1abba`)
  - `/home/alex/Projects/model-memory-plan/model-memory/data/authored.jsonl` (9 rows, `95604ec8819b294749a4049703c05cda00bdf1c409d73303ba61bd5669397237`)
Config SHA-256: `sha256:7b200de193002943d2726c14689ed8560987dd49ea4dd9b7ec4b1cc601cf1fcf`
Build status: `s4_done`
Overall validation: **PASS**

## Counts

| Count | Meta | Actual |
|---|---:|---:|
| `source_rows` | 41321 | 41321 |
| `valid_rows` | 41288 | 41288 |
| `quarantined_rows` | 33 | 33 |
| `terms` | 253838 | 253838 |
| `cms` | 117304 | 117304 |
| `chords` | 40916 | 40916 |
| `attestations` | 116911 | 116911 |

## Stage timings

| Stage | Status | Duration (ms) |
|---|---|---:|
| `s0` | done |  |
| `s1` | done |  |
| `s2` | done | 3972091.5 |
| `s3` | done | 46744.3 |
| `s4` | done | 68665.9 |

## Quarantine

Rows for the current file: 33.

| Line | Reason | Detail |
|---:|---|---|
| 50 | `empty_role` | cm1_terms is empty |
| 1689 | `empty_role` | cm1_terms is empty |
| 6120 | `empty_role` | cm2_terms is empty |
| 6227 | `empty_role` | cm1_terms is empty |
| 8217 | `empty_role` | cm1_terms is empty |
| 12422 | `empty_role` | cm1_terms is empty |
| 14862 | `empty_role` | cm1_terms is empty |
| 15309 | `empty_role` | cm1_terms is empty |
| 15436 | `empty_role` | cm1_terms is empty |
| 17326 | `empty_role` | cm1_terms is empty |
| 17849 | `empty_role` | cm1_terms is empty |
| 18225 | `empty_role` | cm1_terms is empty |
| 19458 | `empty_role` | cm1_terms is empty |
| 22253 | `empty_role` | cm1_terms is empty |
| 22653 | `empty_role` | cm1_terms is empty |
| 23781 | `empty_role` | cm1_terms is empty |
| 24438 | `empty_role` | cm1_terms is empty |
| 24638 | `empty_role` | cm1_terms is empty |
| 25588 | `empty_role` | cm1_terms is empty |
| 26245 | `empty_role` | cm1_terms is empty |
| 27548 | `empty_role` | cm1_terms is empty |
| 29225 | `empty_role` | cm1_terms is empty |
| 30065 | `empty_role` | cm1_terms is empty |
| 34845 | `empty_role` | cm1_terms is empty |
| 35311 | `empty_role` | cm1_terms is empty |
| 35312 | `empty_role` | cm1_terms is empty |
| 35313 | `empty_role` | cm1_terms is empty |
| 35314 | `empty_role` | cm1_terms is empty |
| 35315 | `empty_role` | cm1_terms is empty |
| 36101 | `empty_role` | cm1_terms is empty |
| 38387 | `empty_role` | cm1_terms is empty |
| 39672 | `empty_role` | cm1_terms is empty |
| 40917 | `empty_role` | cm1_terms is empty |

## Vectors

| Field | Nodes | Dim | Subtype | Min norm | Max norm | Bad |
|---|---:|---:|---:|---:|---:|---:|
| `vector` | term 253,838; cm 117,304 | 1024 | 9 | 0.9999998211860657 | 1.0000001192092896 | 0 |
| `sketch` | chord 40,916 | 4096 | 9 | 0.9999998807907104 | 1.0000001192092896 | 0 |

## Indexes

### Standard indexes

| Collection | Name | Key | Unique | Partial |
|---|---|---|---|---|
| `bary_memory` | `_id_` | `{"_id": 1}` | False | `null` |
| `bary_memory` | `node_type_level` | `{"level": 1, "node_type": 1}` | False | `null` |
| `bary_memory` | `terms` | `{"terms": 1}` | False | `null` |
| `bary_memory` | `cm1` | `{"cm1": 1}` | False | `null` |
| `bary_memory` | `bridge` | `{"bridge": 1}` | False | `null` |
| `bary_memory` | `cm2` | `{"cm2": 1}` | False | `null` |
| `bary_memory` | `term_norm_unique` | `{"norm": 1}` | True | `{"node_type": "term"}` |
| `bary_attestations` | `_id_` | `{"_id": 1}` | False | `null` |
| `bary_attestations` | `chord` | `{"chord": 1}` | False | `null` |
| `bary_attestations` | `file_sha_source_line_unique` | `{"file_sha": 1, "source_line": 1}` | True | `null` |
| `bary_quarantine` | `_id_` | `{"_id": 1}` | False | `null` |
| `bary_quarantine` | `file_sha_source_line_unique` | `{"file_sha": 1, "source_line": 1}` | True | `null` |
| `bary_meta` | `_id_` | `{"_id": 1}` | False | `null` |

### Vector indexes

| Name | Status | Queryable | Definition |
|---|---|---|---|
| `bary_vector_1024` | READY | True | `{"fields": [{"numDimensions": 1024, "path": "vector", "quantization": "scalar", "similarity": "cosine", "type": "vector"}, {"path": "node_type", "type": "filter"}, {"path": "level", "type": "filter"}]}` |
| `bary_sketch_4096` | READY | True | `{"fields": [{"numDimensions": 4096, "path": "sketch", "quantization": "scalar", "similarity": "cosine", "type": "vector"}, {"path": "node_type", "type": "filter"}, {"path": "level", "type": "filter"}]}` |

## Validation

| Check | Result |
|---|---|
| `counts` | PASS |
| `referential` | PASS |
| `vectors` | PASS |
| `identity` | PASS |
| `taint` | PASS |
| `order` | PASS |
| `forbidden` | PASS |
| `exact` | PASS |
| `vector_search` | SKIP |

### Validation details

```json
{
  "referential": {
    "ok": true,
    "term_ids": 253838,
    "cm_ids": 117304,
    "chord_ids": 40916,
    "meta_ids": 2658,
    "attestations": 116911,
    "bad_cm_terms": [],
    "bad_cm_term_count": 0,
    "bad_chord_refs": [],
    "bad_chord_ref_count": 0,
    "bad_meta_refs": [],
    "bad_meta_ref_count": 0,
    "bad_att_refs": [],
    "bad_att_ref_count": 0,
    "missing_attestations": [],
    "missing_attestation_count": 0,
    "n_attest_mismatches": [],
    "n_attest_mismatch_count": 0,
    "duplicate_att_keys": 0,
    "bad_file_sha": 75623,
    "unused_terms": [],
    "unused_term_count": 0,
    "unused_cms": [],
    "unused_cm_count": 0,
    "attested_source_lines": 116911
  },
  "identity": {
    "ok": true,
    "bad_cm_ids": [],
    "bad_cm_count": 0,
    "bad_chord_ids": [],
    "bad_chord_count": 0,
    "bad_meta_ids": [],
    "bad_meta_count": 0,
    "bad_att_ids": [],
    "bad_att_count": 0
  },
  "forbidden": {
    "ok": true,
    "found": {},
    "wrong_fields": {
      "chord_has_vector": 0,
      "chord_has_terms": 0,
      "term_cm_has_sketch": 0
    }
  },
  "exact": {
    "ok": true,
    "checks": {
      "term_by_norm": true,
      "cm_by_id": true,
      "cm_by_term": true,
      "chord_by_id": true,
      "chord_by_cm1": true,
      "attestation_by_chord": true,
      "attestation_by_file_line": true
    },
    "details": {
      "term": {
        "norm": "%ile",
        "_id": "sha256:8346b0817d22fc274ac403238650c6c6a9722a60b74e3e9e2f26a3c1856a9054"
      },
      "cm": {
        "terms": [
          "sha256:64b816834ea15ae9000464807019e657e85ce05a6e167fffd703a2ed3ccf1095",
          "sha256:93c1dfa66dfac63221421aa7bdcbc26c3ef724569b0abf303f7c6086edc9db46"
        ]
      },
      "chord": {
        "cm1": "sha256:5720e03810f9f1edc55661a5890463b2103146f4cfbf73cbd86eedf845a93a7c"
      },
      "attestation": {
        "chord": "sha256:866924a09d5f44898fff2e5c42acbe8c421aa601e563cda9e8fc9d751a564eea",
        "source_line": 1
      }
    }
  },
  "vector_search": {
    "ok": null,
    "skipped": true,
    "reason": "vector search disabled or vector indexes skipped"
  }
}
```

## Known gaps

- MB hierarchy (L12–L1) is excluded from this phase.
- No IDF weighting is applied to CM centroids.
- No authored-order channel or `ordered_alias` is stored.
- No per-node vector hash is stored.
- Tension is part of chord identity but not part of the stored sketch.

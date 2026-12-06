# ModelMemory flat build report

Generated: 2026-11-19T17:16:09.487836+00:00
Database: `model_memory`
Source: `/home/alex/Projects/bary-memory/candidates.jsonl`
Source SHA-256: `09e1d075370acb2d4a789d84754d62eb1337cecf0b2851758596b388eb418cad`
  - `/home/alex/Projects/bary-memory/candidates.jsonl` (16319 rows, `61b4159b03f5cb21e81816077edef5d3ffc99c6618e1754a72e253302118591f`)
  - `/home/alex/Projects/model-memory-plan/model-memory/data/authored.jsonl` (2 rows, `e5df9aa3c875c60f843a5862e7397630ceb6a932352280a8fb0348def9481077`)
Config SHA-256: `sha256:183b63fdbc48dc7997ee3548471fe645d4464506dea1001ec74b27331f4c9879`
Build status: `s4_done`
Overall validation: **PASS**

## Counts

| Count | Meta | Actual |
|---|---:|---:|
| `source_rows` | 16321 | 16321 |
| `valid_rows` | 16312 | 16312 |
| `quarantined_rows` | 9 | 9 |
| `terms` | 125145 | 125145 |
| `cms` | 47421 | 47421 |
| `chords` | 16222 | 16222 |
| `attestations` | 16312 | 16312 |

## Stage timings

| Stage | Status | Duration (ms) |
|---|---|---:|
| `s0` | done |  |
| `s1` | done |  |
| `s2` | done | 107344.9 |
| `s3` | done | 50119.1 |
| `s4` | done | 229118.1 |

## Quarantine

Rows for the current file: 9.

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

## Vectors

| Field | Nodes | Dim | Subtype | Min norm | Max norm | Bad |
|---|---:|---:|---:|---:|---:|---:|
| `vector` | term 125,145; cm 47,421 | 1024 | 9 | 0.9999998211860657 | 1.0000001192092896 | 0 |
| `sketch` | chord 16,222 | 4096 | 9 | 0.9999998211860657 | 1.0000001192092896 | 0 |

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
| `vector_search` | PASS |

### Validation details

```json
{
  "referential": {
    "ok": true,
    "term_ids": 125145,
    "cm_ids": 47421,
    "chord_ids": 16222,
    "attestations": 16312,
    "bad_cm_terms": [],
    "bad_cm_term_count": 0,
    "bad_chord_refs": [],
    "bad_chord_ref_count": 0,
    "bad_att_refs": [],
    "bad_att_ref_count": 0,
    "missing_attestations": [],
    "missing_attestation_count": 0,
    "n_attest_mismatches": [],
    "n_attest_mismatch_count": 0,
    "duplicate_att_keys": 0,
    "bad_file_sha": 0,
    "unused_terms": [],
    "unused_term_count": 0,
    "unused_cms": [],
    "unused_cm_count": 0,
    "attested_source_lines": 16312
  },
  "identity": {
    "ok": true,
    "bad_cm_ids": [],
    "bad_cm_count": 0,
    "bad_chord_ids": [],
    "bad_chord_count": 0,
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
        "chord": "sha256:d6d334cc13b526d79c4564a5d587cbfea0f8f058aaf58e7e8503eb26234222db",
        "source_line": 1
      }
    }
  },
  "vector_search": {
    "ok": true,
    "skipped": false,
    "cm_rank": 1,
    "chord_rank": 1,
    "cm_query_id": "sha256:5720e03810f9f1edc55661a5890463b2103146f4cfbf73cbd86eedf845a93a7c",
    "chord_query_id": "sha256:d6d334cc13b526d79c4564a5d587cbfea0f8f058aaf58e7e8503eb26234222db",
    "cm_hits": [
      {
        "_id": "sha256:5720e03810f9f1edc55661a5890463b2103146f4cfbf73cbd86eedf845a93a7c",
        "score": 0.9954378604888916
      },
      {
        "_id": "sha256:6ace4d46dcca1c6e70f75cfd41a04f118f84eacc249ed476b5e0e80578473a57",
        "score": 0.8434395790100098
      },
      {
        "_id": "sha256:d5e66448f8ddcac1bd97d0ad76545cda220039781a41af94d6d9c8453631f2fd",
        "score": 0.8324527740478516
      },
      {
        "_id": "sha256:eaca5f80381adb71753b3fa348d5fea35e07b4a20864a096330604da53d4219e",
        "score": 0.7791843414306641
      },
      {
        "_id": "sha256:496ee5ea825a5c2e837dba58ec4025f7ba4d6f3ac26b5efccb981b8495990722",
        "score": 0.7556469440460205
      }
    ],
    "chord_hits": [
      {
        "_id": "sha256:d6d334cc13b526d79c4564a5d587cbfea0f8f058aaf58e7e8503eb26234222db",
        "score": 0.9998502731323242
      },
      {
        "_id": "sha256:df1a559942d36c989d52662169a7388eeb794deb75dafc6bedc90e8c9adec0b6",
        "score": 0.5580027103424072
      },
      {
        "_id": "sha256:ddc09153884ec51f9c94bf52d796b374924d598f121581334b27cc33b80b0d96",
        "score": 0.5419080257415771
      },
      {
        "_id": "sha256:7425702f69df4310d59f4653d16d16ab9b6f52f43aca47c715e0872f1c82ded7",
        "score": 0.5337114334106445
      },
      {
        "_id": "sha256:f824326aea28ad29caefe13e40a5b51da3633f207251ececa8b41d2ee5872db6",
        "score": 0.5330119132995605
      }
    ]
  }
}
```

## Known gaps

- MB hierarchy (L12–L1) is excluded from this phase.
- No IDF weighting is applied to CM centroids.
- No authored-order channel or `ordered_alias` is stored.
- No per-node vector hash is stored.
- Tension is part of chord identity but not part of the stored sketch.

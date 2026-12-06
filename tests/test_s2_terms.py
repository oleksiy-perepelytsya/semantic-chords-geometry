from __future__ import annotations

import dataclasses
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mm.config import load_config
from mm.embed import EmbeddingCache
from mm.ids import term_id
from mm.ingest import scan_source
from mm.s2_terms import collect_terms, run_s2
from mm.vectors import VECTOR_SUBTYPE, l2_normalise, pack_vec, unpack_vec, vector_sha


class FakeEmbedder:
    model = "fake-embedder"
    dim = 1024

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        out = []
        for text in texts:
            seed = int.from_bytes(
                hashlib.sha256(text.encode("utf-8")).digest()[:8], "little"
            )
            rng = np.random.default_rng(seed)
            out.append(l2_normalise(rng.standard_normal(self.dim).astype(np.float32)))
        return out


def make_row(terms: list[str]) -> str:
    return json.dumps(
        {
            "cm1_terms": terms[:2],
            "bridge_terms": terms[2:4],
            "cm2_terms": terms[4:6],
            "tension": {"cm1": None, "cm2": None},
            "source_mb_id": "mb",
            "source_level": 12,
            "author": "test",
            "rationale": "test",
            "grounding_probes": [],
        }
    )


class S2VectorTests(unittest.TestCase):
    def test_pack_vec_is_subtype_9_and_roundtrips(self) -> None:
        vector = l2_normalise(np.arange(8, dtype=np.float32))
        packed = pack_vec(vector)
        assert packed is not None
        self.assertEqual(packed.subtype, VECTOR_SUBTYPE)
        unpacked = unpack_vec(packed, dim=8)
        np.testing.assert_allclose(unpacked, vector, rtol=1e-6)

    def test_vector_sha_is_stable(self) -> None:
        vector = np.arange(4, dtype=np.float32)
        self.assertEqual(vector_sha(vector), vector_sha(vector.copy()))

    def test_l2_normalise_rejects_zero(self) -> None:
        with self.assertRaises(ValueError):
            l2_normalise(np.zeros(4, dtype=np.float32))


class S2CacheTests(unittest.TestCase):
    def test_sqlite_cache_roundtrip_and_model_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.sqlite"
            vector = l2_normalise(np.arange(8, dtype=np.float32))
            with EmbeddingCache(path, model="m1", dim=8) as cache:
                cache.put_many({"alpha": vector})
                found = cache.get_many(["alpha", "missing"])
                self.assertEqual(list(found), ["alpha"])
                np.testing.assert_allclose(found["alpha"], vector)
                self.assertEqual(cache.count(), 1)

            with EmbeddingCache(path, model="m2", dim=8, read_only=True) as cache:
                self.assertEqual(cache.get_many(["alpha"]), {})
                self.assertEqual(cache.count(), 0)

    def test_read_only_missing_cache_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with EmbeddingCache(
                Path(tmp) / "absent.sqlite", model="m", dim=8, read_only=True
            ) as cache:
                self.assertEqual(cache.get_many(["alpha"]), {})
                self.assertEqual(cache.count(), 0)


class S2TermTests(unittest.TestCase):
    def test_collect_terms_deduplicates_and_sorts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.jsonl"
            path.write_text(
                make_row(["B", "a", "c", "d", "e", "f"]) + "\n"
                + make_row(["a", "g", "c", "d", "h", "f"]) + "\n",
                encoding="utf-8",
            )
            scan = scan_source(path)
            self.assertEqual(
                collect_terms(scan), ["a", "b", "c", "d", "e", "f", "g", "h"]
            )
            self.assertEqual(term_id("a"), term_id("a"))

    def test_dry_run_reports_cache_misses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = tmp_path / "source.jsonl"
            source.write_text(make_row(["a", "b", "c", "d", "e", "f"]) + "\n")
            base = load_config()
            config = dataclasses.replace(
                base,
                source_path=source,
                authored_path=None,
                embedding_cache_path=tmp_path / "cache.sqlite",
            )
            result = run_s2(config, dry_run=True)
            self.assertTrue(result["dry_run"])
            self.assertEqual(result["terms"], 6)
            self.assertEqual(result["cached"], 0)
            self.assertEqual(result["would_embed"], 6)

    def test_dry_run_uses_provided_scan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = tmp_path / "source.jsonl"
            source.write_text(make_row(["a", "b", "c", "d", "e", "f"]) + "\n")
            scan = scan_source(source)
            source.unlink()
            base = load_config()
            config = dataclasses.replace(
                base,
                source_path=source,
                authored_path=None,
                embedding_cache_path=tmp_path / "cache.sqlite",
            )
            # A deleted file proves the stage reads the passed scan, not disk.
            result = run_s2(config, dry_run=True, scan=scan)
            self.assertEqual(result["terms"], 6)


if __name__ == "__main__":
    unittest.main()

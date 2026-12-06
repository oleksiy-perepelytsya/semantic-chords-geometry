from __future__ import annotations

import unittest
from datetime import datetime, timezone

from mm.config import load_config
from mm.ids import H, canonical_json, normalize_term
from mm.s0_bootstrap import ZERO_COUNTS, build_document


class S0ConfigTests(unittest.TestCase):
    def test_config_loads_and_hashes(self) -> None:
        config = load_config()
        self.assertEqual(config.schema_version, "flat-v1")
        self.assertEqual(config.mongo.database, "model_memory")
        self.assertEqual(config.embedding["model"], "qwen3-embedding:0.6b")
        self.assertEqual(config.embedding["d"], 1024)
        self.assertEqual(config.embedding_io["batch_size"], 32)
        self.assertEqual(config.embedding_io["num_thread"], 4)
        self.assertTrue(
            str(config.embedding_cache_path).endswith("cache/term_embeddings.sqlite")
        )
        self.assertEqual(config.sketch["m"], 4096)
        self.assertEqual(config.sketch["seeds"], [17, 29, 43])
        self.assertTrue(config.config_sha.startswith("sha256:"))
        self.assertEqual(len(config.config_sha), len("sha256:") + 64)

    def test_protected_database_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_config(database="barygraph_poc")
        with self.assertRaises(ValueError):
            load_config(database="admin")

    def test_canonical_json_and_id_are_stable(self) -> None:
        value = {"b": 2, "a": 1}
        self.assertEqual(canonical_json(value), b'{"a":1,"b":2}')
        self.assertEqual(H("x", value), H("x", {"a": 1, "b": 2}))
        self.assertNotEqual(H("x", value), H("y", value))

    def test_normalize_term(self) -> None:
        self.assertEqual(normalize_term("  Adam  "), "adam")
        self.assertEqual(normalize_term("ASH\tMAKING"), "ash making")

    def test_build_document(self) -> None:
        config = load_config()
        now = datetime.now(timezone.utc)
        doc = build_document(config, now)
        self.assertEqual(doc["_id"], "build")
        self.assertEqual(doc["status"], "s0_done")
        self.assertEqual(doc["config_sha"], config.config_sha)
        self.assertEqual(doc["counts"], ZERO_COUNTS)
        self.assertEqual(doc["node_types"]["term"], 15)
        self.assertEqual(doc["vector_fields"]["chord"], "sketch")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pymongo.errors import PyMongoError

from mm.config import PROJECT_ROOT, load_config
from mm.db import connect
from mm.ids import base_shape_id, meta_chord_id, meta_shape_id
from mm.ingest import scan_sources
from mm.meta_ingest import _snapshot_child_id, run_meta_import
from mm.meta_chords import BASE_SKETCH_PROFILE
from mm.migrate_v2 import run_migration
from mm.s0_bootstrap import write_build_meta
from mm.s1_ingest import run_s1
from mm.s2_terms import run_s2
from mm.s3_cm import run_s3
from mm.s4_chords import run_s4
from mm.search import ContextSearchService
from mm.s5_indexes import run_s5
from mm.vectors import l2_normalise, unpack_vec

MONGO_URI = "mongodb://localhost:27117/?directConnection=true"
DB_NAME = "model_memory_p2_test"
DIM = 1024


def _mongo_available() -> bool:
    try:
        client = connect(MONGO_URI, timeout_ms=1_000)
    except (PyMongoError, OSError):
        return False
    client.close()
    return True


class FakeEmbedder:
    model = "fake-embedder"
    dim = DIM

    def embed(self, texts):
        out = []
        for text in texts:
            rng = np.random.default_rng(abs(hash(text)) % (2**32))
            out.append(l2_normalise(rng.normal(size=DIM).astype(np.float32)))
        return out


def _row(a, b, c, tension) -> str:
    return json.dumps(
        {
            "cm1_terms": a,
            "bridge_terms": b,
            "cm2_terms": c,
            "tension": tension,
            "author": "test",
        }
    ) + "\n"


@unittest.skipUnless(_mongo_available(), "MongoDB on :27117 is not reachable")
class MigrateV2IntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tmp = Path(self.tmp.name)
        self.source = tmp / "source.jsonl"
        self.authored = tmp / "authored.jsonl"
        self.source.write_text(
            _row(["alpha", "beta"], ["gamma"], ["delta"], {"cm1": "+", "cm2": "+"})
            + _row(["epsilon"], ["zeta"], ["eta"], {"cm1": "-", "cm2": None})
            + _row(["theta"], ["iota"], ["kappa"], None),
            encoding="utf-8",
        )
        self._old_cache = os.environ.get("MODEL_MEMORY_EMBED_CACHE")
        os.environ["MODEL_MEMORY_EMBED_CACHE"] = str(tmp / "cache.sqlite")
        self.addCleanup(self._restore_cache)
        self.client = connect(MONGO_URI)
        self.addCleanup(self.client.close)
        self.client.drop_database(DB_NAME)
        self.addCleanup(self.client.drop_database, DB_NAME)

    def _restore_cache(self) -> None:
        if self._old_cache is None:
            os.environ.pop("MODEL_MEMORY_EMBED_CACHE", None)
        else:
            os.environ["MODEL_MEMORY_EMBED_CACHE"] = self._old_cache

    def _flat_config(self):
        return load_config(
            PROJECT_ROOT / "config" / "flat-v1.json",
            database=DB_NAME,
            source_path=str(self.source),
            authored_path=str(self.authored),
        )

    def _v2_config(self):
        return load_config(
            PROJECT_ROOT / "config" / "mm-v2.json",
            database=DB_NAME,
            source_path=str(self.source),
            authored_path=str(self.authored),
        )

    def _build_flat(self) -> None:
        config = self._flat_config()
        scan = scan_sources(config.source_paths)
        write_build_meta(config, force=True)
        run_s1(config, scan=scan)
        with patch(
            "mm.s2_terms.resolve_model_fingerprint",
            return_value="sha256:test-fingerprint",
        ):
            run_s2(config, embedder=FakeEmbedder(), scan=scan)
        run_s3(config, scan=scan)
        run_s4(config, scan=scan)

    def test_backfills_both_channels_and_metadata(self) -> None:
        self._build_flat()
        db = self.client[DB_NAME]
        before = {
            "chords": db.bary_memory.count_documents({"node_type": "chord"}),
            "attestations": db.bary_attestations.count_documents({}),
        }
        old_sketches = {
            doc["_id"]: unpack_vec(doc["sketch"], 4096)
            for doc in db.bary_memory.find(
                {"node_type": "chord"}, {"sketch": 1}
            )
        }

        config = self._v2_config()
        result = run_migration(config, apply=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result["chords"]["processed"], 3)
        self.assertTrue(result["chords"]["within_tolerance"])

        meta = db.bary_meta.find_one({"_id": "build"})
        self.assertEqual(meta["schema_version"], "mm-v2")
        geometry_id = meta["geometry_id"]
        self.assertTrue(geometry_id.startswith("sha256:"))

        for doc in db.bary_memory.find({"node_type": "chord"}):
            self.assertEqual(doc["sketch_profile"], BASE_SKETCH_PROFILE)
            self.assertEqual(doc["depth"], 0)
            self.assertEqual(doc["level"], 13)
            self.assertEqual(doc["shape_id"], base_shape_id())
            self.assertEqual(doc["geometry_id"], geometry_id)
            self.assertEqual(doc["vector_status"], "ready")
            self.assertEqual(doc["tension_vector_status"], "ready")
            self.assertIn(doc["tension_key"], {"p,p", "m,u", "u,u"})

            raw = unpack_vec(doc["sketch_raw"])
            unit = unpack_vec(doc["sketch"])
            np.testing.assert_allclose(
                raw / np.float32(doc["sketch_norm"]), unit, atol=1e-5
            )
            np.testing.assert_allclose(
                unit, old_sketches[doc["_id"]], atol=1e-5
            )
            tension = unpack_vec(doc["sketch_tension"])
            self.assertAlmostEqual(float(np.linalg.norm(tension)), 1.0, places=5)
            self.assertGreater(doc["sketch_tension_norm"], 0.0)

        for node_type in ("term", "cm"):
            self.assertEqual(
                db.bary_memory.count_documents(
                    {
                        "node_type": node_type,
                        "geometry_id": geometry_id,
                        "vector_status": "ready",
                    }
                ),
                db.bary_memory.count_documents({"node_type": node_type}),
            )

        self.assertEqual(
            db.bary_memory.count_documents({"node_type": "chord"}),
            before["chords"],
        )
        self.assertEqual(
            db.bary_attestations.count_documents({}), before["attestations"]
        )

        # A second run is a no-op.
        again = run_migration(config, apply=True)
        self.assertEqual(again["chords"]["processed"], 0)
        self.assertEqual(again["chords"]["written"], 0)

        # S5 validates both channels and the mm-v2 metadata.
        s5 = run_s5(
            config,
            validate_only=True,
            skip_vector=True,
            report_path=Path(self.tmp.name) / "report.md",
            json_report_path=Path(self.tmp.name) / "report.json",
        )
        self.assertTrue(s5["ok"], s5["validation"]["sections"].get("v2"))
        self.assertTrue(s5["validation"]["sections"]["v2"]["ok"])

    def _chord_snapshot(self, cid: str) -> dict:
        db = self.client[DB_NAME]
        doc = db.bary_memory.find_one({"_id": cid, "node_type": "chord"})

        def terms(cm_ref: str) -> list[str]:
            cm = db.bary_memory.find_one({"_id": cm_ref, "node_type": "cm"})
            labels = {
                t["_id"]: (t.get("text") or t["norm"])
                for t in db.bary_memory.find(
                    {"_id": {"$in": cm["terms"]}, "node_type": "term"}
                )
            }
            return [labels[t] for t in cm["terms"]]

        return {
            "cm1_terms": terms(doc["cm1"]),
            "bridge_terms": terms(doc["bridge"]),
            "cm2_terms": terms(doc["cm2"]),
            "tension": doc["tension"],
        }

    def test_meta_import_round_trip(self) -> None:
        self._build_flat()
        config = self._v2_config()
        run_migration(config, apply=True)
        db = self.client[DB_NAME]
        chords = list(db.bary_memory.find({"node_type": "chord"}).limit(3))
        ids = [doc["_id"] for doc in chords]
        snaps = {cid: self._chord_snapshot(cid) for cid in ids}
        tension = {"cm1": "+", "cm2": None}
        row = {
            "cm1_chord_id": ids[0],
            "bridge_chord_id": ids[1],
            "cm2_chord_id": ids[2],
            "tension": tension,
            "chords_by_id": {cid: snaps[cid] for cid in ids},
            "author": "test",
            "grounding_probes": ["probe"],
        }
        corrupted = {**row}
        bad_snapshot = dict(snaps[ids[0]])
        bad_snapshot["cm1_terms"] = [*bad_snapshot["cm1_terms"], "zzz-corrupt"]
        corrupted["chords_by_id"] = {
            ids[0]: bad_snapshot,
            ids[1]: snaps[ids[1]],
            ids[2]: snaps[ids[2]],
        }
        synthetic = {
            "cm1_terms": ["syn-alpha"],
            "bridge_terms": ["syn-beta"],
            "cm2_terms": ["syn-gamma"],
            "tension": {"cm1": "+", "cm2": "+"},
        }
        synthetic_id = _snapshot_child_id(synthetic)
        missing = {**row, "cm2_chord_id": synthetic_id}
        missing["chords_by_id"] = {
            ids[0]: snaps[ids[0]],
            ids[1]: snaps[ids[1]],
            synthetic_id: synthetic,
        }

        path = Path(self.tmp.name) / "meta.jsonl"
        path.write_text(
            "\n".join(json.dumps(r) for r in (row, corrupted, missing)) + "\n",
            encoding="utf-8",
        )
        result = run_meta_import(config, path=path, apply=True)
        outcomes = {o["source_line"]: o["status"] for o in result["manifest"]}
        self.assertEqual(
            outcomes, {1: "accepted", 2: "quarantined", 3: "quarantined"}
        )

        parent_id = meta_chord_id(ids[0], ids[1], ids[2], tension)
        node = db.bary_memory.find_one({"_id": parent_id})
        self.assertEqual(node["node_type"], "meta_chord")
        self.assertEqual(node["depth"], 1)
        self.assertEqual(node["level"], 12)
        self.assertEqual(
            node["shape_id"], meta_shape_id([base_shape_id()] * 3)
        )
        self.assertEqual(node["sketch_profile"], "tensor3-child4096-v1")
        self.assertEqual(
            node["tension_sketch_profile"], "tensor5-child4096-tau4-v1"
        )
        self.assertEqual(node["vector_status"], "ready")
        self.assertEqual(node["tension_vector_status"], "ready")
        self.assertEqual(node["tension_key"], "p,u")
        self.assertEqual(node["n_attest"], 1)
        self.assertEqual(
            db.bary_attestations.count_documents({"object_id": parent_id}), 1
        )

        # Idempotent rerun: no new attestations.
        before = db.bary_attestations.count_documents({})
        run_meta_import(config, path=path, apply=True)
        self.assertEqual(db.bary_attestations.count_documents({}), before)

        # The per-file manifest is persisted.
        import hashlib as _hashlib

        file_sha = _hashlib.sha256(path.read_bytes()).hexdigest()
        meta_doc = db.bary_meta.find_one({"_id": "build"})
        self.assertIn(
            file_sha[:12],
            meta_doc["migrations"]["meta_import"]["manifests"],
        )

    def test_recursive_meta_import_and_depth_limit(self) -> None:
        self._build_flat()
        config = self._v2_config()
        run_migration(config, apply=True)
        db = self.client[DB_NAME]
        chords = [d["_id"] for d in db.bary_memory.find({"node_type": "chord"}).limit(3)]
        plus = {"cm1": "+", "cm2": "+"}

        r1 = {
            "node_type": "meta_chord",
            "cm1_id": chords[0],
            "bridge_id": chords[1],
            "cm2_id": chords[2],
            "tension": plus,
            "author": "t",
        }
        p1 = meta_chord_id(chords[0], chords[1], chords[2], plus)
        null_tension = {"cm1": "+", "cm2": None}
        r2 = {
            "node_type": "meta_chord",
            "cm1_id": p1,
            "bridge_id": chords[1],
            "cm2_id": chords[2],
            "tension": null_tension,
            "author": "t",
        }
        r3 = {
            "node_type": "meta_chord",
            "cm1_id": chords[0],
            "bridge_id": chords[0],
            "cm2_id": chords[2],
            "tension": plus,
            "author": "t",
        }

        # A depth chain 1..13: the 13th exceeds meta_max_depth (12).
        chain_tension = {"cm1": "-", "cm2": "+"}
        chain_ids: list[str] = []
        chain_rows = []
        previous = chords[0]
        for _ in range(13):
            row = {
                "node_type": "meta_chord",
                "cm1_id": previous,
                "bridge_id": chords[1],
                "cm2_id": chords[2],
                "tension": chain_tension,
                "author": "chain",
            }
            chain_rows.append(row)
            previous = meta_chord_id(
                previous, chords[1], chords[2], chain_tension
            )
            chain_ids.append(previous)

        path = Path(self.tmp.name) / "recursive.jsonl"
        path.write_text(
            "\n".join(json.dumps(r) for r in (r1, r2, r3, *chain_rows)) + "\n",
            encoding="utf-8",
        )
        result = run_meta_import(config, path=path, apply=True)
        reasons = Counter(o["reason"] for o in result["manifest"])
        self.assertEqual(reasons.get("depth_limit"), 1)

        p2 = meta_chord_id(p1, chords[1], chords[2], null_tension)
        node2 = db.bary_memory.find_one({"_id": p2})
        self.assertEqual(node2["depth"], 2)
        self.assertEqual(node2["level"], 11)
        # depth 12 accepted, depth 13 rejected.
        self.assertIsNotNone(db.bary_memory.find_one({"_id": chain_ids[11]}))
        self.assertEqual(db.bary_memory.find_one({"_id": chain_ids[11]})["depth"], 12)
        self.assertIsNone(db.bary_memory.find_one({"_id": chain_ids[12]}))

        # Repeated reference in two roles is role-distinct, not a cycle.
        repeated = meta_chord_id(chords[0], chords[0], chords[2], plus)
        self.assertIsNotNone(db.bary_memory.find_one({"_id": repeated}))

        # S5 accepts typed meta attestations and both profiles.
        s5 = run_s5(
            config,
            validate_only=True,
            skip_vector=True,
            report_path=Path(self.tmp.name) / "rec-report.md",
            json_report_path=Path(self.tmp.name) / "rec-report.json",
        )
        self.assertTrue(s5["ok"], s5["validation"]["sections"])
        self.assertTrue(s5["validation"]["sections"]["referential"]["ok"])
        self.assertTrue(s5["validation"]["sections"]["identity"]["ok"])

        service = ContextSearchService(config, client=self.client)
        try:
            meta_hits = service.search_relations(
                relation_id=p1,
                score_mode="role_additive",
                tension_mode="compatible",
                top_k=5,
            )
            self.assertEqual(meta_hits["node_type"], "meta_chord")
            self.assertEqual(meta_hits["results"][0]["id"], p1)
            self.assertAlmostEqual(meta_hits["results"][0]["score"], 1.0, places=5)

            virtual = service.search_meta_chords(
                chords[0], chords[1], chords[2], tension=plus, top_k=5
            )
            self.assertEqual(virtual["node_type"], "meta_chord")
            self.assertEqual(virtual["results"][0]["id"], p1)

            base_hits = service.search_relations(relation_id=chords[0], top_k=5)
            self.assertTrue(
                all(view["node_type"] == "chord" for view in base_hits["results"])
            )
            self.assertTrue(
                all(
                    view["node_type"] == "meta_chord"
                    for view in meta_hits["results"]
                )
            )
        finally:
            service.close()

    def test_relation_search_and_traversal(self) -> None:
        self._build_flat()
        config = self._v2_config()
        run_migration(config, apply=True)
        db = self.client[DB_NAME]
        cid = db.bary_memory.find_one({"node_type": "chord"})["_id"]
        service = ContextSearchService(config, client=self.client)
        try:
            structural = service.search_relations(
                relation_id=cid,
                score_mode="role_additive",
                tension_mode="compatible",
                top_k=5,
            )
            self.assertEqual(structural["execution"], "exact")
            self.assertTrue(structural["geometry_id"].startswith("sha256:"))
            self.assertEqual(structural["results"][0]["id"], cid)
            self.assertAlmostEqual(structural["results"][0]["score"], 1.0, places=5)
            self.assertEqual(
                structural["results"][0]["tension_compatibility"], 1.0
            )

            geometric = service.search_relations(
                relation_id=cid, score_mode="sketch_cosine", top_k=3
            )
            self.assertEqual(geometric["score_mode"], "sketch_cosine")
            self.assertEqual(geometric["results"][0]["id"], cid)
            self.assertGreater(geometric["results"][0]["score"], 0.999)

            view = service.get_relation(cid, include_attestations=True)
            self.assertEqual(view["node_type"], "chord")
            self.assertEqual(len(view["cm1"]["terms"]), 2)
            self.assertTrue(view["attestations"])

            expanded = service.expand_relation(cid)
            self.assertIn(cid, expanded["objects_by_id"])
            self.assertEqual(service.parents(cid), [])
        finally:
            service.close()


if __name__ == "__main__":
    unittest.main()
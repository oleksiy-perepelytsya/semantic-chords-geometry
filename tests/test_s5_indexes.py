from __future__ import annotations

import unittest

from mm.config import PROJECT_ROOT, load_config
from mm.s5_indexes import (
    _definitions_equal,
    _index_matches,
    standard_index_specs,
    validate_taint_and_order,
    vector_index_specs,
)


class S5IndexSpecTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()

    def test_standard_indexes_match_the_plan(self) -> None:
        specs = standard_index_specs(self.config)
        nodes = {
            options["name"]: (keys, options)
            for keys, options in specs[self.config.mongo.nodes]
        }
        self.assertEqual(
            set(nodes),
            {
                "node_type_level",
                "terms",
                "cm1",
                "bridge",
                "cm2",
                "term_norm_unique",
            },
        )
        keys, options = nodes["term_norm_unique"]
        self.assertEqual(keys, {"norm": 1})
        self.assertTrue(options["unique"])
        self.assertEqual(
            options["partialFilterExpression"], {"node_type": "term"}
        )
        atts = {
            options["name"]: (keys, options)
            for keys, options in specs[self.config.mongo.attestations]
        }
        self.assertEqual(set(atts), {"chord", "file_sha_source_line_unique"})
        self.assertTrue(atts["file_sha_source_line_unique"][1]["unique"])

    def test_vector_indexes_match_the_plan(self) -> None:
        specs = {spec["name"]: spec for spec in vector_index_specs(self.config)}
        self.assertEqual(set(specs), {"bary_vector_1024", "bary_sketch_4096"})
        vector_fields = specs["bary_vector_1024"]["definition"]["fields"]
        sketch_fields = specs["bary_sketch_4096"]["definition"]["fields"]
        self.assertEqual(vector_fields[0]["path"], "vector")
        self.assertEqual(vector_fields[0]["numDimensions"], 1024)
        self.assertEqual(vector_fields[0]["quantization"], "scalar")
        self.assertEqual(sketch_fields[0]["path"], "sketch")
        self.assertEqual(sketch_fields[0]["numDimensions"], 4096)
        self.assertEqual(sketch_fields[0]["quantization"], "scalar")
        for fields in (vector_fields, sketch_fields):
            self.assertEqual(
                [field["path"] for field in fields if field["type"] == "filter"],
                ["node_type", "level"],
            )

    def test_index_matching(self) -> None:
        existing = {
            "key": {"node_type": 1, "level": 1},
            "unique": False,
        }
        self.assertTrue(
            _index_matches(
                existing,
                {"node_type": 1, "level": 1},
                {"name": "node_type_level"},
            )
        )
        self.assertFalse(
            _index_matches(
                existing,
                {"node_type": 1},
                {"name": "node_type_level"},
            )
        )
        self.assertFalse(
            _index_matches(
                existing,
                {"node_type": 1, "level": 1},
                {"name": "node_type_level", "unique": True},
            )
        )

    def test_definition_equality_is_order_insensitive(self) -> None:
        self.assertTrue(
            _definitions_equal(
                {"fields": [{"type": "vector", "path": "vector"}]},
                {"fields": [{"path": "vector", "type": "vector"}]},
            )
        )
        self.assertFalse(
            _definitions_equal(
                {"fields": [{"type": "vector", "path": "vector"}]},
                {"fields": [{"type": "vector", "path": "sketch"}]},
            )
        )

    def test_pure_taint_and_order_checks(self) -> None:
        result = validate_taint_and_order()
        self.assertTrue(result["taint"]["ok"])
        self.assertTrue(result["order"]["ok"])


class S5V2IndexSpecTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(PROJECT_ROOT / "config" / "mm-v2.json")

    def test_v2_standard_indexes_added(self) -> None:
        specs = standard_index_specs(self.config)
        nodes = {options["name"] for _keys, options in specs[self.config.mongo.nodes]}
        self.assertIn("node_type_cm1", nodes)
        self.assertIn("node_type_bridge", nodes)
        self.assertIn("node_type_cm2", nodes)
        self.assertIn("node_type_shape", nodes)
        self.assertIn("node_type_depth", nodes)
        atts = {
            options["name"]
            for _keys, options in specs[self.config.mongo.attestations]
        }
        self.assertIn("object_id", atts)
        self.assertIn("object_type", atts)

    def test_v2_vector_indexes_match_the_plan(self) -> None:
        specs = {spec["name"]: spec for spec in vector_index_specs(self.config)}
        self.assertTrue(
            {
                "bary_vector_1024",
                "bary_sketch_4096",
                "bary_vector_1024_v2",
                "bary_sketch_4096_v2",
                "bary_tension_sketch_4096_v2",
            }.issubset(specs)
        )

        def filters(name):
            fields = specs[name]["definition"]["fields"]
            return [f["path"] for f in fields if f["type"] == "filter"]

        self.assertEqual(
            filters("bary_vector_1024_v2"),
            ["node_type", "geometry_id", "vector_status"],
        )
        self.assertEqual(
            filters("bary_sketch_4096_v2"),
            ["node_type", "shape_id", "geometry_id", "vector_status", "tension_key"],
        )
        self.assertEqual(
            filters("bary_tension_sketch_4096_v2"),
            [
                "node_type",
                "shape_id",
                "geometry_id",
                "tension_vector_status",
                "tension_key",
            ],
        )
        tension_vector = specs["bary_tension_sketch_4096_v2"]["definition"][
            "fields"
        ][0]
        self.assertEqual(tension_vector["path"], "sketch_tension")
        self.assertEqual(tension_vector["numDimensions"], 4096)

    def test_flat_v1_has_no_v2_indexes(self) -> None:
        flat = load_config()
        names = {spec["name"] for spec in vector_index_specs(flat)}
        self.assertEqual(names, {"bary_vector_1024", "bary_sketch_4096"})


if __name__ == "__main__":
    unittest.main()

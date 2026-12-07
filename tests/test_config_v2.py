from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mm.config import PROJECT_ROOT, load_config

V2_PATH = PROJECT_ROOT / "config" / "mm-v2.json"


def _write_config(tmp: Path, mutate) -> Path:
    raw = json.loads(V2_PATH.read_text(encoding="utf-8"))
    mutate(raw)
    path = tmp / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


class V2ConfigTests(unittest.TestCase):
    def test_flat_v1_hash_is_unchanged(self) -> None:
        config = load_config()
        self.assertEqual(config.schema_version, "flat-v1")
        self.assertFalse(config.is_v2)
        self.assertEqual(
            config.config_sha,
            "sha256:183b63fdbc48dc7997ee3548471fe645d4464506dea1001ec74b27331f4c9879",
        )

    def test_v2_loads_profiles(self) -> None:
        config = load_config(V2_PATH)
        self.assertTrue(config.is_v2)
        self.assertEqual(config.schema_version, "mm-v2")
        self.assertEqual(config.base_sketch["seeds"], [17, 29, 43])
        self.assertEqual(config.meta_sketch["seeds"], [101, 103, 107])
        self.assertEqual(
            config.base_tension_sketch["factor_dims"],
            [1024, 1024, 1024, 4, 4],
        )
        self.assertEqual(
            config.meta_tension_sketch["factor_dims"],
            [4096, 4096, 4096, 4, 4],
        )
        self.assertEqual(config.role_weights, (0.25, 0.5, 0.25))
        self.assertEqual(config.meta_max_depth, 12)
        self.assertEqual(config.node_types["meta_chord"]["base_level"], 13)
        self.assertEqual(config.vector_fields["meta_chord"], "sketch")

    def test_geometry_id_is_stable_and_generation_sensitive(self) -> None:
        config = load_config(V2_PATH)
        first = config.geometry_id(mu_sha="mu-a")
        self.assertEqual(first, config.geometry_id(mu_sha="mu-a"))
        self.assertNotEqual(first, config.geometry_id(mu_sha="mu-b"))
        self.assertNotEqual(
            first, config.geometry_id(mu_sha="mu-a", model_fingerprint="fp")
        )

    def test_search_config_sha_ignores_content_identity(self) -> None:
        config = load_config(V2_PATH)
        self.assertTrue(config.search_config_sha().startswith("sha256:"))
        self.assertEqual(
            config.search_config_sha(), config.search_config_sha()
        )

    def test_profiles_have_fingerprints(self) -> None:
        config = load_config(V2_PATH)
        fingerprints = config.profile_fingerprints()
        self.assertEqual(
            set(fingerprints),
            {"base", "meta", "base_tension", "meta_tension"},
        )
        self.assertTrue(all(v.startswith("sha256:") for v in fingerprints.values()))


class V2ValidationTests(unittest.TestCase):
    def test_bad_role_weights_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_config(
                Path(tmp), lambda raw: raw.__setitem__("role_weights", [0.2, 0.2, 0.2])
            )
            with self.assertRaises(ValueError):
                load_config(path)

    def test_depth_over_limit_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            def mutate(raw):
                raw["meta_max_depth"] = 13
                raw["node_types"]["meta_chord"]["max_depth"] = 13
            path = _write_config(Path(tmp), mutate)
            with self.assertRaises(ValueError):
                load_config(path)

    def test_wrong_base_tension_dims_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            def mutate(raw):
                raw["base_tension_sketch"]["factor_dims"] = [1024, 1024, 4, 4]
            path = _write_config(Path(tmp), mutate)
            with self.assertRaises(ValueError):
                load_config(path)

    def test_missing_meta_shape_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_config(
                Path(tmp), lambda raw: raw["node_types"].pop("meta_chord")
            )
            with self.assertRaises(ValueError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from mm.embed import EmbeddingCache, resolve_model_fingerprint
from mm.vectors import l2_normalise

FP_A = "sha256:aaa"
FP_B = "sha256:bbb"


def _vector(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalise(rng.normal(size=8).astype(np.float32))


class FingerprintCacheTests(unittest.TestCase):
    def test_fingerprint_scopes_reads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.sqlite"
            vector = _vector()
            with EmbeddingCache(
                path, model="m", dim=8, model_fingerprint=FP_A
            ) as cache:
                cache.put_many({"alpha": vector})
                self.assertEqual(cache.count(), 1)
                self.assertIn("alpha", cache.get_many(["alpha"]))

            with EmbeddingCache(
                path, model="m", dim=8, model_fingerprint=FP_B
            ) as cache:
                self.assertEqual(cache.get_many(["alpha"]), {})
                self.assertEqual(cache.count(), 0)

    def test_legacy_cache_adopts_under_verified_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.sqlite"
            vector = _vector(1)
            # Simulate a cache written before the fingerprint column existed.
            with EmbeddingCache(path, model="m", dim=8) as cache:
                cache.put_many({"alpha": vector})

            with EmbeddingCache(
                path,
                model="m",
                dim=8,
                model_fingerprint=FP_A,
                adopt_existing=True,
                adoption_provenance="operator:test",
            ) as cache:
                self.assertEqual(cache.adopted, 1)
                found = cache.get_many(["alpha"])
                self.assertIn("alpha", found)
                np.testing.assert_allclose(found["alpha"], vector)

            # A different digest does not see the adopted rows.
            with EmbeddingCache(
                path, model="m", dim=8, model_fingerprint=FP_B
            ) as cache:
                self.assertEqual(cache.get_many(["alpha"]), {})

    def test_legacy_rows_reused_without_explicit_adoption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.sqlite"
            vector = _vector(2)
            # Legacy cache: key model+norm, fingerprint column unset.
            with EmbeddingCache(path, model="m", dim=8) as cache:
                cache.put_many({"alpha": vector})

            # A resolved fingerprint must not invalidate the legacy rows.
            with EmbeddingCache(
                path, model="m", dim=8, model_fingerprint=FP_A, read_only=True
            ) as cache:
                self.assertIn("alpha", cache.get_many(["alpha"]))
                self.assertEqual(cache.count(), 1)

    def test_no_fingerprint_preserves_legacy_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.sqlite"
            with EmbeddingCache(path, model="m", dim=8) as cache:
                cache.put_many({"alpha": _vector()})
            with EmbeddingCache(path, model="m", dim=8) as cache:
                self.assertIn("alpha", cache.get_many(["alpha"]))
                self.assertEqual(cache.count(), 1)


def _fake_tags(payload: dict):
    response = MagicMock()
    response.read.return_value = json.dumps(payload).encode("utf-8")
    context = MagicMock()
    context.__enter__.return_value = response
    context.__exit__.return_value = False
    return context


class ResolveFingerprintTests(unittest.TestCase):
    def test_matches_model_and_prefixes_digest(self) -> None:
        payload = {
            "models": [
                {"name": "other", "digest": "fff"},
                {"name": "qwen3-embedding:0.6b", "digest": "abc123"},
            ]
        }
        with patch(
            "mm.embed.urllib.request.urlopen",
            return_value=_fake_tags(payload),
        ):
            fingerprint = resolve_model_fingerprint(
                "http://127.0.0.1:11435", "qwen3-embedding:0.6b"
            )
        self.assertEqual(fingerprint, "sha256:abc123")

    def test_strips_embed_path_and_returns_none_when_missing(self) -> None:
        payload = {"models": [{"name": "other", "digest": "fff"}]}
        with patch(
            "mm.embed.urllib.request.urlopen",
            return_value=_fake_tags(payload),
        ) as urlopen:
            fingerprint = resolve_model_fingerprint(
                "http://127.0.0.1:11435/api/embed", "qwen3-embedding:0.6b"
            )
        self.assertIsNone(fingerprint)
        called_url = urlopen.call_args.args[0]
        self.assertEqual(called_url, "http://127.0.0.1:11435/api/tags")

    def test_unreachable_returns_none(self) -> None:
        from urllib.error import URLError

        with patch(
            "mm.embed.urllib.request.urlopen",
            side_effect=URLError("down"),
        ):
            self.assertIsNone(
                resolve_model_fingerprint(
                    "http://127.0.0.1:11435", "qwen3-embedding:0.6b"
                )
            )


if __name__ == "__main__":
    unittest.main()
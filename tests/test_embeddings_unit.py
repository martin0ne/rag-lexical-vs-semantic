# tests/test_embeddings_unit.py
import io
import json
import os
import unittest
from unittest import mock

os.environ["EMBED_MOCK"] = "1"  # ustaw PRZED importem-zależnym zachowaniem
import retrieval_embeddings as emb


class _FakeResp:
    """Minimalny stand-in za odpowiedź urlopen: context manager + .read() z JSON-em."""

    def __init__(self, payload):
        self._data = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, *a, **kw):
        return self._data


class TestEmbedUnit(unittest.TestCase):
    def setUp(self):
        os.environ["EMBED_MOCK"] = "1"  # odporność na kolejność (live test czyści env)

    def test_cosine_identity_and_orthogonal(self):
        self.assertAlmostEqual(emb.cosine([1.0, 0.0], [1.0, 0.0]), 1.0, places=6)
        self.assertAlmostEqual(emb.cosine([1.0, 0.0], [0.0, 1.0]), 0.0, places=6)

    def test_cosine_zero_norm_guarded(self):
        self.assertEqual(emb.cosine([0.0, 0.0], [1.0, 1.0]), 0.0)

    def test_mock_embed_deterministic_and_dim(self):
        v1 = emb.embed(["faktura vat"], "document")[0]
        v2 = emb.embed(["faktura vat"], "document")[0]
        self.assertEqual(v1, v2)                 # deterministyczny
        self.assertEqual(len(v1), emb.MOCK_DIM)  # poprawny wymiar

    def test_embed_rejects_bad_kind(self):
        with self.assertRaises(ValueError):
            emb.embed(["x"], "nonsense")

    def test_cosine_rejects_length_mismatch(self):
        with self.assertRaises(ValueError):
            emb.cosine([1, 2, 3], [1, 2])

    def test_embed_server_without_embeddings_is_actionable(self):
        # WYŁĄCZ mock — testujemy realną ścieżkę HTTP (serwer odpowiada 200 ale {"error": ...}).
        with mock.patch.dict(os.environ, {"EMBED_MOCK": "0"}), \
                mock.patch("urllib.request.urlopen",
                           return_value=_FakeResp({"error": {"message": "no embedding model"}})):
            with self.assertRaises(ConnectionError) as ctx:
                emb.embed(["faktura vat"], "document")
        self.assertIn("model", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

# tests/test_embeddings_unit.py
import os
import unittest

os.environ["EMBED_MOCK"] = "1"  # ustaw PRZED importem-zależnym zachowaniem
import retrieval_embeddings as emb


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


if __name__ == "__main__":
    unittest.main()

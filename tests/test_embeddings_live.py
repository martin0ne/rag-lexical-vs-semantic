# tests/test_embeddings_live.py
import os
import unittest

# UWAGA: brak EMBED_MOCK — ten test celuje w REALNY serwer.
os.environ.pop("EMBED_MOCK", None)
import retrieval_embeddings as emb


def _server_up():
    try:
        emb.embed(["ping"], "query")
        return True
    except Exception:
        return False


@unittest.skipUnless(_server_up(), "LM Studio Local Server niedostępny — pomijam live test")
class TestEmbeddingsLive(unittest.TestCase):
    def test_real_embed_returns_consistent_vectors(self):
        vecs = emb.embed(["termin złożenia deklaracji", "faktura korygująca"], "document")
        self.assertEqual(len(vecs), 2)
        self.assertEqual(len(vecs[0]), len(vecs[1]))   # spójny wymiar
        self.assertGreater(len(vecs[0]), 100)          # realny model (nomic = 768)


if __name__ == "__main__":
    unittest.main()

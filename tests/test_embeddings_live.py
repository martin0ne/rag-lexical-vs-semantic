# tests/test_embeddings_live.py
import os
import unittest

import retrieval_embeddings as emb


def _force_real():
    # Live test celuje w REALNY serwer — wymuś brak mocka w RUNTIME, nie tylko
    # przy imporcie (discover importuje też mock-testy, które ustawiają EMBED_MOCK=1).
    os.environ.pop("EMBED_MOCK", None)


def _server_up():
    _force_real()
    try:
        emb.embed(["ping"], "query")
        return True
    except Exception:
        return False


@unittest.skipUnless(_server_up(), "LM Studio Local Server niedostępny — pomijam live test")
class TestEmbeddingsLive(unittest.TestCase):
    def setUp(self):
        _force_real()

    def test_real_embed_returns_consistent_vectors(self):
        vecs = emb.embed(["termin złożenia deklaracji", "faktura korygująca"], "document")
        self.assertEqual(len(vecs), 2)
        self.assertEqual(len(vecs[0]), len(vecs[1]))   # spójny wymiar
        self.assertGreater(len(vecs[0]), 100)          # realny model (nomic = 768)


if __name__ == "__main__":
    unittest.main()

# tests/test_embeddings_index.py
import os
import tempfile
import unittest

os.environ["EMBED_MOCK"] = "1"
import retrieval_embeddings as emb

CHUNKS = [
    {"file": "a.md", "start": 1, "end": 1, "text": "termin jpk"},
    {"file": "b.md", "start": 1, "end": 1, "text": "faktura korygująca"},
]


class TestEmbeddingsIndex(unittest.TestCase):
    def setUp(self):
        os.environ["EMBED_MOCK"] = "1"  # odporność na kolejność (live test czyści env)

    def test_search_returns_sorted_scored_chunks(self):
        idx = emb.Embeddings(CHUNKS)
        res = idx.search("faktura korygująca", k=2)
        self.assertEqual(len(res), 2)
        self.assertGreaterEqual(res[0][0], res[1][0])  # malejąco po kosinusie
        self.assertIn(res[0][1]["file"], {"a.md", "b.md"})

    def test_cache_skips_recompute_on_second_build(self):
        with tempfile.TemporaryDirectory() as d:
            emb.embed_calls["mock"] = 0
            emb.Embeddings(CHUNKS, cache_dir=d)
            first = emb.embed_calls["mock"]
            self.assertEqual(first, 2)          # zembedowano 2 chunki
            emb.Embeddings(CHUNKS, cache_dir=d)  # ten sam korpus
            self.assertEqual(emb.embed_calls["mock"], first)  # zero nowych wywołań


if __name__ == "__main__":
    unittest.main()

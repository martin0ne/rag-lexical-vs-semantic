# tests/test_corpus.py
import json
import os
import unittest

from chunking import chunk_corpus

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestCorpus(unittest.TestCase):
    def test_corpus_chunks_exist(self):
        chunks = chunk_corpus(os.path.join(ROOT, "corpus"))
        self.assertGreaterEqual(len(chunks), 8)

    def test_every_query_expect_file_exists(self):
        with open(os.path.join(ROOT, "queries.json"), encoding="utf-8") as f:
            queries = json.load(f)
        self.assertGreaterEqual(len(queries), 6)
        files = {c["file"] for c in chunk_corpus(os.path.join(ROOT, "corpus"))}
        for q in queries:
            self.assertTrue(q["q"].strip(), f"puste zapytanie: {q}")
            self.assertIn(q["expect"], files, f"expect '{q['expect']}' nie istnieje w korpusie")
            self.assertIn(q["type"], {"exact", "paraphrase"})


if __name__ == "__main__":
    unittest.main()

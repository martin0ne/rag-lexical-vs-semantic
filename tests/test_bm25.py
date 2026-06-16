# tests/test_bm25.py
import unittest

from retrieval_bm25 import Bm25

CHUNKS = [
    {"file": "a.md", "start": 1, "end": 2, "text": "termin JPK_V7M do 25 dnia miesiąca"},
    {"file": "b.md", "start": 1, "end": 2, "text": "obowiązek przesyłania ewidencji elektronicznej"},
    {"file": "c.md", "start": 1, "end": 2, "text": "faktura korygująca i nota"},
]


class TestBm25(unittest.TestCase):
    def test_exact_term_ranks_right_chunk_first(self):
        bm = Bm25(CHUNKS)
        top = bm.search("JPK_V7M", k=3)
        self.assertTrue(top)
        self.assertEqual(top[0][1]["file"], "a.md")

    def test_inflection_prefix_match(self):
        bm = Bm25(CHUNKS)
        top = bm.search("faktury", k=3)  # "faktury" ~ "faktura" (prefiks ≥5)
        self.assertEqual(top[0][1]["file"], "c.md")

    def test_no_match_returns_empty(self):
        bm = Bm25(CHUNKS)
        self.assertEqual(bm.search("kryptowaluty", k=3), [])


if __name__ == "__main__":
    unittest.main()

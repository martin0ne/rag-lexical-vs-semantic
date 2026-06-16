# tests/test_compare.py
import json
import os
import tempfile
import unittest

os.environ["EMBED_MOCK"] = "1"
import compare


class TestCompareLogic(unittest.TestCase):
    def test_rank_of_expect(self):
        results = [(0.9, {"file": "b.md"}), (0.5, {"file": "a.md"})]
        self.assertEqual(compare.rank_of_expect(results, "a.md"), 2)
        self.assertIsNone(compare.rank_of_expect(results, "z.md"))

    def test_verdict(self):
        self.assertEqual(compare.verdict(1, 3), "BM25")
        self.assertEqual(compare.verdict(3, 1), "embeddingi")
        self.assertEqual(compare.verdict(2, 2), "remis")
        self.assertEqual(compare.verdict(None, 1), "embeddingi")
        self.assertEqual(compare.verdict(None, None), "oba pudłują")


class TestCompareRun(unittest.TestCase):
    def setUp(self):
        os.environ["EMBED_MOCK"] = "1"  # odporność na kolejność (live test czyści env)

    def test_run_end_to_end_writes_report(self):
        with tempfile.TemporaryDirectory() as d:
            corpus = os.path.join(d, "corpus")
            os.makedirs(corpus)
            with open(os.path.join(corpus, "a.md"), "w", encoding="utf-8") as f:
                f.write("# JPK\ntermin jpk_v7m do 25 dnia\n")
            qpath = os.path.join(d, "q.json")
            with open(qpath, "w", encoding="utf-8") as f:
                json.dump([{"q": "jpk_v7m", "type": "exact", "expect": "a.md"}], f)
            report = os.path.join(d, "out.md")
            rows = compare.run(corpus, qpath, k=3, report_path=report)
            self.assertEqual(len(rows), 1)
            self.assertTrue(os.path.exists(report))
            with open(report, encoding="utf-8") as f:
                self.assertIn("BM25 vs", f.read())


if __name__ == "__main__":
    unittest.main()

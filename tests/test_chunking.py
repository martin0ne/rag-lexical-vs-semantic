# tests/test_chunking.py
import os
import tempfile
import unittest

from chunking import tokenize, chunk_corpus


class TestChunking(unittest.TestCase):
    def test_tokenize_lowercases_and_drops_short(self):
        self.assertEqual(tokenize("Faktura VAT a"), ["faktura", "vat"])

    def test_chunk_corpus_splits_on_headings_with_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "doc.md"), "w", encoding="utf-8") as f:
                f.write("# Sekcja A\ntreść a\n# Sekcja B\ntreść b\n")
            chunks = chunk_corpus(d)
            self.assertEqual(len(chunks), 2)
            self.assertEqual(chunks[0]["file"], "doc.md")
            self.assertEqual(chunks[0]["start"], 1)
            self.assertIn("Sekcja A", chunks[0]["text"])
            self.assertIn("Sekcja B", chunks[1]["text"])


if __name__ == "__main__":
    unittest.main()

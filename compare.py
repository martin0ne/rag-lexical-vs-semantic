"""Ławka porównawcza: BM25 vs embeddingi na jednym korpusie. CLI + raport .md. Pure stdlib.

Użycie:
    python3 compare.py [--corpus corpus] [--queries queries.json] [-k 3]
                       [--report reports/porownanie-bm25-vs-embeddings.md]
    EMBED_MOCK=1 python3 compare.py     # offline, bez LM Studio (wektory nie-semantyczne)
"""
import argparse
import json
import os

from chunking import chunk_corpus
from retrieval_bm25 import Bm25
import retrieval_embeddings as emb


def load_queries(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rank_of_expect(results, expect_file):
    for rank, (_score, chunk) in enumerate(results, 1):
        if chunk["file"] == expect_file:
            return rank
    return None


def verdict(bm25_rank, emb_rank):
    if bm25_rank is None and emb_rank is None:
        return "oba pudłują"
    if emb_rank is None:
        return "BM25"
    if bm25_rank is None:
        return "embeddingi"
    if bm25_rank < emb_rank:
        return "BM25"
    if emb_rank < bm25_rank:
        return "embeddingi"
    return "remis"


def _fmt_hits(results):
    if not results:
        return "—"
    return "; ".join(f"{c['file']}:{c['start']}-{c['end']} ({s})" for s, c in results)


def run(corpus_dir, queries_path, k, report_path):
    chunks = chunk_corpus(corpus_dir)
    bm = Bm25(chunks)
    emb_index, emb_error = None, None
    try:
        emb_index = emb.Embeddings(chunks, cache_dir=corpus_dir)
    except ConnectionError as e:
        emb_error = str(e)

    rows = []
    for q in load_queries(queries_path):
        bm_res = bm.search(q["q"], k=k)
        bm_rank = rank_of_expect(bm_res, q["expect"])
        if emb_index is not None:
            em_res = emb_index.search(q["q"], k=k)
            em_rank = rank_of_expect(em_res, q["expect"])
            v = verdict(bm_rank, em_rank)
        else:
            em_res, em_rank, v = [], None, "N/A (embeddingi niedostępne)"
        rows.append({"q": q["q"], "type": q.get("type", "?"), "expect": q["expect"],
                     "bm_rank": bm_rank, "em_rank": em_rank, "verdict": v,
                     "bm_res": bm_res, "em_res": em_res})

    _print_cli(rows, emb.is_mock(), emb_error)
    if report_path:
        _write_report(rows, emb.is_mock(), emb_error, k, report_path, len(chunks))
    return rows


def _summary(rows):
    wins = {}
    for r in rows:
        wins[r["verdict"]] = wins.get(r["verdict"], 0) + 1
    return wins


def _print_cli(rows, mock, emb_error):
    header = "=== BM25 vs EMBEDDINGI ==="
    if mock:
        header += "  [TRYB MOCK — wektory nie-semantyczne, tylko test pipeline'u]"
    print(header)
    if emb_error:
        print(f"[!] Embeddingi N/A: {emb_error}\n")
    for r in rows:
        print(f"\nQ ({r['type']}): {r['q']}   →  oczekiwany: {r['expect']}")
        print(f"  BM25 (rank {r['bm_rank']}): {_fmt_hits(r['bm_res'])}")
        print(f"  EMB  (rank {r['em_rank']}): {_fmt_hits(r['em_res'])}")
        print(f"  WERDYKT: {r['verdict']}")
    print(f"\nPodsumowanie: {_summary(rows)}")


def _write_report(rows, mock, emb_error, k, path, n_chunks):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines = ["# Porównanie: BM25 vs embeddingi", ""]
    if mock:
        lines += ["> ⚠️ **TRYB MOCK** — wektory zastępcze, wynik NIE oddaje semantyki. "
                  "Uruchom z realnym LM Studio, by zobaczyć tezę.", ""]
    if emb_error:
        lines += [f"> ⚠️ Embeddingi niedostępne: {emb_error}", ""]
    lines += [f"Korpus: {n_chunks} chunków · top-k = {k}", "",
              "| # | Typ | Zapytanie | Oczekiwany | rank BM25 | rank EMB | Wygrywa |",
              "|---|-----|-----------|------------|-----------|----------|---------|"]
    for i, r in enumerate(rows, 1):
        lines.append(f"| {i} | {r['type']} | {r['q']} | {r['expect']} | "
                     f"{r['bm_rank']} | {r['em_rank']} | **{r['verdict']}** |")
    lines += ["", "## Podsumowanie", "",
              ", ".join(f"{kk}: {vv}" for kk, vv in _summary(rows).items()), ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="BM25 vs embeddingi — ławka porównawcza")
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--queries", default="queries.json")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--report", default="reports/porownanie-bm25-vs-embeddings.md")
    args = ap.parse_args()
    run(args.corpus, args.queries, args.k, args.report)


if __name__ == "__main__":
    main()

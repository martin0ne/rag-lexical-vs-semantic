"""BM25 — retrieval leksykalny (vendor z kb-rag). Pure stdlib.

Interfejs współdzielony z retrieval_embeddings: search(query, k) -> [(score, chunk)].
"""
import math

from chunking import tokenize

PREFIX_MIN = 5  # min wspólny prefiks dla tolerancji polskiej fleksji


def _common_prefix_len(a, b):
    n = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        n += 1
    return n


def expand_term(q, vocabulary):
    # Uwaga: łączy warianty tylko przy wspólnym prefiksie ≥ PREFIX_MIN znaków — rdzenie
    # krótsze (np. 'kasa'/'kasowy') nie są łączone (to świadome uproszczenie, nie stemmer).
    if len(q) < PREFIX_MIN:
        return {q} if q in vocabulary else set()
    matches = set()
    for t in vocabulary:
        if t == q or (len(t) >= PREFIX_MIN and _common_prefix_len(t, q) >= PREFIX_MIN):
            matches.add(t)
    return matches


class Bm25:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = []   # [{"tf": {...}, "len": int}]
        self.df = {}
        for c in chunks:
            toks = tokenize(c["text"])
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self.docs.append({"tf": tf, "len": len(toks)})
            for t in tf:
                self.df[t] = self.df.get(t, 0) + 1
        self.N = len(chunks)
        self.avgdl = (sum(d["len"] for d in self.docs) / self.N) if self.N else 0.0

    def search(self, query, k=5):
        if not self.N:
            return []
        scores = [0.0] * self.N
        for q in set(tokenize(query)):
            terms = expand_term(q, self.df)
            if not terms:
                continue
            group_df = sum(1 for d in self.docs if any(t in d["tf"] for t in terms))
            if not group_df:
                continue
            idf = math.log((self.N - group_df + 0.5) / (group_df + 0.5) + 1.0)
            for i, d in enumerate(self.docs):
                tf = sum(d["tf"].get(t, 0) for t in terms)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * d["len"] / self.avgdl)
                scores[i] += idf * (tf * (self.k1 + 1)) / denom
        # Sortuj malejąco PO SAMYM score; przy remisie kolejność wejścia (sort stabilny),
        # spójnie z embeddingami. round do 4 miejsc — też jak embeddingi.
        ranked = sorted(((s, i) for i, s in enumerate(scores) if s > 0),
                        key=lambda si: si[0], reverse=True)
        return [(round(s, 4), self.chunks[i]) for s, i in ranked[:k]]

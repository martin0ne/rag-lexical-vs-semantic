"""Embeddingi — retrieval semantyczny przez LM Studio (lokalnie, 0 PLN). Pure stdlib.

Kosinus od zera. Tryb mock (EMBED_MOCK=1) na offline/testy.
nomic-embed wymaga prefiksu zadania: 'search_document: ' / 'search_query: '.
Interfejs współdzielony z retrieval_bm25: Embeddings(chunks).search(query, k).
"""
import hashlib
import json
import math
import os
import urllib.error
import urllib.request

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5")
MOCK_DIM = 64

_PREFIX = {"document": "search_document: ", "query": "search_query: "}

# liczniki wywołań (do testów cache)
embed_calls = {"http": 0, "mock": 0}


def is_mock():
    return os.environ.get("EMBED_MOCK") == "1"


def _mock_vector(text):
    """Deterministyczny pseudo-wektor (NIE semantyczny) — tylko do testów pipeline'u."""
    vec = [0.0] * MOCK_DIM
    for tok in text.split():
        h = int(hashlib.sha1(tok.encode("utf-8")).hexdigest(), 16)
        vec[h % MOCK_DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def embed(texts, kind):
    """Lista wektorów. kind: 'document' | 'query' (dokleja prefiks nomic)."""
    if kind not in _PREFIX:
        raise ValueError(f"kind must be 'document' or 'query', got {kind!r}")
    prefixed = [_PREFIX[kind] + t for t in texts]
    if is_mock():
        embed_calls["mock"] += len(prefixed)
        return [_mock_vector(t) for t in prefixed]
    payload = {"model": EMBED_MODEL, "input": prefixed}
    req = urllib.request.Request(
        f"{LLM_BASE_URL}/embeddings",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer lm-studio"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.load(r)
    except (urllib.error.URLError, OSError) as e:
        raise ConnectionError(
            f"LM Studio nieosiągalny pod {LLM_BASE_URL} ({e}). "
            "Uruchom Local Server w LM Studio i załaduj model embeddingowy, "
            "albo ustaw EMBED_MOCK=1 do testu offline."
        ) from e
    if not data.get("data"):
        # Serwer LM Studio odpowiedział HTTP 200, ale bez embeddingów (np. zły EMBED_MODEL
        # albo brak załadowanego modelu embeddingowego → JSON {"error": {...}}).
        err = data.get("error")
        detail = err.get("message") if isinstance(err, dict) else (err or "brak pola 'data' w odpowiedzi")
        raise ConnectionError(
            f"Serwer LM Studio odpowiedział, ale bez embeddingów — załaduj model "
            f"embeddingowy i/lub sprawdź EMBED_MODEL (={EMBED_MODEL!r}). Szczegóły: {detail}"
        )
    embed_calls["http"] += len(prefixed)
    vecs = [row["embedding"] for row in sorted(data["data"], key=lambda d: d["index"])]
    dims = {len(v) for v in vecs}
    if len(dims) != 1:
        raise ValueError(f"Niespójny wymiar wektorów: {dims}")
    return vecs


def cosine(a, b):
    if len(a) != len(b):
        raise ValueError(f"Niespójny wymiar wektorów: {len(a)} vs {len(b)}")
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


class Embeddings:
    CACHE = ".embed-index.json"

    def __init__(self, chunks, cache_dir=None):
        self.chunks = chunks
        self.vectors = None
        # Manifest po treści (hash) — wykrywa nie tylko zmianę granic linii, ale i edycję
        # treści chunku o tych samych granicach → każda zmiana korpusu unieważnia cache.
        manifest = [
            f"{c['file']}:{c['start']}-{c['end']}:"
            f"{hashlib.sha1(c['text'].encode('utf-8')).hexdigest()[:12]}"
            for c in chunks
        ]
        model_id = "MOCK" if is_mock() else EMBED_MODEL
        cache_path = os.path.join(cache_dir, self.CACHE) if cache_dir else None

        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path, encoding="utf-8") as f:
                    cached = json.load(f)
                if cached.get("model") == model_id and cached.get("manifest") == manifest:
                    self.vectors = cached["vectors"]
            except (json.JSONDecodeError, OSError, KeyError):
                self.vectors = None

        if self.vectors is None:
            self.vectors = embed([c["text"] for c in chunks], "document")
            if cache_path:
                try:
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump({"model": model_id, "manifest": manifest,
                                   "vectors": self.vectors}, f)
                except OSError:
                    # best-effort cache — brak zapisu = pełny re-embed przy następnym runie (świadome)
                    pass

    def search(self, query, k=5):
        if not self.chunks:
            return []
        qv = embed([query], "query")[0]
        scored = [(cosine(qv, v), self.chunks[i]) for i, v in enumerate(self.vectors)]
        scored.sort(key=lambda t: t[0], reverse=True)
        return [(round(s, 4), c) for s, c in scored[:k]]

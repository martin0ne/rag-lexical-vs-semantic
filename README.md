# rag-lexical-vs-semantic

Ławka porównawcza retrievalu pod **RAG**: **BM25 (leksykalny)** vs **embeddingi (semantyczny)**
na jednym korpusie — z werdyktem, kiedy który wygrywa. Pure Python stdlib, embeddingi liczone
lokalnie (LM Studio, 0 PLN, dane nie wychodzą z maszyny).

## Po co to (realne zastosowania)

Semantyczny retrieval to silnik „asystenta wiedzy nad dokumentami":
- **Biuro rachunkowe:** księgowa pyta „ile mam czasu na rozliczenie VAT", system znajduje
  procedurę, choć dokument mówi „termin złożenia JPK_V7M do 25. dnia".
- **Bank / instytucja finansowa:** pracownik pyta naturalnym językiem o politykę kredytową
  lub procedurę AML/KYC; system odnajduje właściwy fragment regulacji wewnętrznej.
- **Helpdesk:** klient opisuje problem swoimi słowami, system trafia w właściwy artykuł.

Ta ławka uczy **osądu**: kiedy embeddingi są warte zachodu, a kiedy BM25 wystarcza.

## BM25 vs embeddingi — w skrócie

| | BM25 (leksykalny) | Embeddingi (semantyczny) |
|---|---|---|
| Liczy | dopasowanie słów | podobieństwo znaczenia (kosinus wektorów) |
| Wygrywa na | twardych terminach, kodach (JPK_V7M, VAT-7K) | parafrazach, innym brzmieniu pytania |
| Słaby na | parafrazach | rzadki token utopiony w gęstym klastrze tematycznym |
| Koszt / utrzymanie | zero (stdlib) | lokalny model (LM Studio), wektory w cache |

## Jak odpalić

```bash
# 1) offline (wektory zastępcze, tylko sprawdzenie pipeline'u)
EMBED_MOCK=1 python3 compare.py

# 2) realnie: uruchom LM Studio → Local Server → załaduj model embeddingowy
#    (domyślnie text-embedding-nomic-embed-text-v1.5), potem:
python3 compare.py

# testy
EMBED_MOCK=1 python3 -m unittest discover -s tests -p "test_*.py" -v
```

Konfiguracja przez env: `LLM_BASE_URL` (domyślnie `http://localhost:1234/v1`), `EMBED_MODEL`, `EMBED_MOCK=1`.

## Gotcha: prefiks zadania (nomic-embed)

Model `nomic-embed-text` wymaga prefiksu: dokumenty embeduje się z `search_document: `,
a zapytania z `search_query: `. Bez tego jakość retrievalu spada. Patrz `retrieval_embeddings.py`.

## Co pokazał realny przebieg (ciekawy wynik)

Na realnym `nomic-embed-text-v1.5` embeddingi okazały się **bardzo mocne na izolowanych kodach**:
gdy dokument docelowy zawiera dokładny token (np. `JPK_V7M`, `VAT-7K`), embeddingi trafiają go
na pierwsze miejsce równie pewnie jak BM25 (stąd sporo remisów). BM25 wygrywa wtedy, gdy rzadki
kod tonie w **gęstym klastrze tematycznym** — zapytanie `WIS stawka podatku dla towaru lub usługi`
przy kilku dokumentach o stawkach: embeddingi rozkładają similarity po całym klastrze i gubią
target, a BM25 wyłapuje rzadki token `WIS` (wysokie IDF). Embeddingi wygrywają na parafrazach,
które **nie dzielą słów kluczowych** z dokumentem (np. „pismo zmieniające wartość transakcji gdy
klient oddał produkt" → faktura korygująca) — tam BM25 nie ma czego dopasować. To jest właśnie
osąd, którego uczy ta ławka: semantyka opłaca się przy różnorodnym języku userów, nie przy
twardych, unikalnych kodach.

## Wyniki

Aktualny raport: [`reports/porownanie-bm25-vs-embeddings.md`](reports/porownanie-bm25-vs-embeddings.md).

## Ścieżka skalowania: kiedy wejść w bazę wektorową

Tu kosinus liczony jest po prostu po wszystkich wektorach (brute force) — przy setkach
chunków to mikrosekundy. Realna **baza wektorowa** (FAISS / Chroma / sqlite-vec) z indeksem
przybliżonym (ANN) zarabia na siebie dopiero przy ~100k+ wektorów. Interfejs `Embeddings`
jest tak wydzielony, że podmiana składnicy wektorów nie rusza reszty.

## Struktura

- `chunking.py` — wspólny podział na chunki (vendor z mojego skilla `kb-rag`).
- `retrieval_bm25.py` — scorer leksykalny BM25.
- `retrieval_embeddings.py` — embeddingi (LM Studio przez `urllib`) + kosinus + tryb mock.
- `compare.py` — harness side-by-side + raport.
- `corpus/` — syntetyczne dokumenty (ZERO danych osobowych).
- `queries.json` — zapytania ewaluacyjne (exact / paraphrase).

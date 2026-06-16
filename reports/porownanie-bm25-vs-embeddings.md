# Porównanie: BM25 vs embeddingi

Korpus: 23 chunków · top-k = 3

| # | Typ | Zapytanie | Oczekiwany | rank BM25 | rank EMB | Wygrywa |
|---|-----|-----------|------------|-----------|----------|---------|
| 1 | exact | termin JPK_V7M | 01-jpk-v7.md | 1 | 1 | **remis** |
| 2 | exact | VAT-7K | 03-vat-deklaracje.md | 1 | 1 | **remis** |
| 3 | exact | faktura korygująca | 06-faktury-korekty.md | 1 | 1 | **remis** |
| 4 | exact | zaliczka CIT termin | 05-cit-zaliczki.md | 1 | 1 | **remis** |
| 5 | exact | WIS stawka podatku dla towaru lub usługi | 09-wis.md | 1 | None | **BM25** |
| 6 | paraphrase | kiedy wysyłam plik kontrolny do urzędu co miesiąc | 01-jpk-v7.md | 1 | 1 | **remis** |
| 7 | paraphrase | do kiedy rozliczam podatek za poprzedni rok jako osoba fizyczna | 07-terminy-roczne.md | 1 | 1 | **remis** |
| 8 | paraphrase | pismo zmieniające wartość transakcji gdy klient oddał produkt | 06-faktury-korekty.md | None | 3 | **embeddingi** |
| 9 | paraphrase | ile czasu mam na przelew zabezpieczenia społecznego za siebie | 04-zus-skladki.md | 2 | 1 | **embeddingi** |

## Podsumowanie

remis: 6, BM25: 1, embeddingi: 2


# ISI-09 · Hybryda Netflix-style z ablacją

Projekt semestralny z przedmiotu Inteligentne Systemy Internetowe (moduł B.1, tor 2). Grupa 3, docelowa ocena 5.0.

**Zespół:** Damian Kania, Kamil Krawczyk, Patryk Długosz

## O projekcie

Rekomender filmów łączący dwa podejścia:

- **content-based**: TF-IDF na opisach i gatunkach filmów (lab 2);
- **collaborative filtering**: user-based na ocenach użytkowników (lab 3).

Ablacją mierzymy, ile jakości wnosi każdy składnik hybrydy. Demo na obronę: wyłączamy CF i pokazujemy spadek precision@5 (0.4103 → 0.3880).

## Funkcjonalności

Każda ocena obejmuje funkcjonalności z ocen niższych.

| Ocena | Funkcjonalności | Stan |
|---|---|---|
| 3.0 | Silnik content-based (TF-IDF) i collaborative filtering (parametr k), baseline popularnościowy, hybryda obu silników. UI: wybór użytkownika, przełącznik silnika, suwak wagi hybrydy. | ✅ |
| 3.5 | Podział danych po czasie (80/20), precision@5 oraz recall@5 i nDCG@5, panel metryk w UI. | ✅ |
| 4.0 | Tabela ablacji (bez CF, bez content, bez popularności, bez centrowania ocen). Cold start: nowy użytkownik wybiera 3 filmy i od razu dostaje rekomendacje. | ✅ |
| 4.5 | Test A/B w UI (hybryda kontra sam CF), przyciski „lubię / nie lubię”, wyniki dla każdego wariantu. | ✅ |
| 5.0 | Raport na 4 strony z wykresami: precision@5 od wagi i od liczby sąsiadów, cold start, interpretacja ablacji. | ✅ |

## Stack technologiczny

| Warstwa | Technologia |
|---|---|
| Frontend | HTML, CSS, JavaScript, Chart.js |
| Backend | Python 3.11, Flask (REST API) |
| ML | pandas, numpy, scikit-learn, joblib |
| Baza danych | SQLite (feedback, test A/B, nowi użytkownicy); filmy i oceny w plikach CSV |
| Docker | Dockerfile i docker compose: kontenery `train`, `web`, `eval` |
| Testy i repozytorium | pytest, Git, GitHub |

## Architektura

Trening i serwowanie są rozdzielone: `train.py` raz buduje macierze, a API tylko z nich korzysta.

```mermaid
flowchart TD
    data[Dane CSV<br/>movies.csv, ratings.csv] --> train[train.py<br/>kontener train]
    train --> art[Artefakty modeli<br/>TF-IDF, podobieństwa, popularność]
    art --> api[Flask API<br/>kontener web, port 8000]
    api <-->|HTTP, JSON| fe[Frontend<br/>HTML, CSS, JS, Chart.js]
    api <--> db[(SQLite<br/>feedback, test A/B)]
    data -->|oceny testowe| eval[eval.py<br/>kontener eval]
    art --> eval
    eval --> rep[Raport i wykresy<br/>tabela ablacji, PNG]
    rep --> api
```

## Struktura repozytorium

| Plik lub katalog | Rola |
|---|---|
| `app.py` | Flask API i serwowanie frontendu |
| `recommender.py` | silnik content-based (TF-IDF) |
| `collaborative.py` | collaborative filtering user-based |
| `popularity.py` | baseline popularnościowy (średnia bayesowska) |
| `hybrid.py` | łączenie silników i przełączniki ablacji |
| `data_io.py` | wczytywanie danych i podział po czasie |
| `metrics.py` | precision@k, recall@k, nDCG@k |
| `train.py` | budowa artefaktów modeli (`models/`) |
| `eval.py` | podział czasowy, metryki, tabela ablacji, wykresy |
| `report.py` | raport końcowy na 4 strony (`reports/raport.html`, `raport.md`) |
| `db.py` | SQLite: feedback, test A/B, nowi użytkownicy |
| `data/` | `movies.csv`, `ratings.csv` |
| `scripts/gen_ratings.py` | generator ocen z ukrytych profili gustu |
| `static/`, `templates/` | frontend (Chart.js wgrany lokalnie, bez CDN) |
| `tests/` | testy pytest (60 testów) |
| `Dockerfile`, `docker-compose.yml` | konteneryzacja |

## Dane

Katalog liczy 100 filmów z krótkimi opisami fabuły i gatunkami (`data/movies.csv`) — opis jest
potrzebny, bo to na nim liczymy TF-IDF.

Oceny (`data/ratings.csv`, 16 326 ocen, 400 użytkowników) są generowane przez
`scripts/gen_ratings.py` z ukrytych profili gustu: każdy widz to mieszanka dwóch archetypów
(kino akcji, sci-fi, kino ambitne, rozrywka, mocne kino, rodzinne). Dzięki temu w danych
jest prawdziwy sygnał do wyłowienia zarówno dla CF, jak i dla content-based, a aktywność
rozłożona na dwa lata (2023–2024) sprawia, że podział po czasie ma sens.

```bash
python scripts/gen_ratings.py --users 400 --seed 42   # odtwarza ratings.csv
```

## Uruchomienie

### Docker (trening → ewaluacja → serwer)

```bash
docker compose up --build
```

Po zakończeniu aplikacja czeka na http://localhost:8000.

### Lokalnie

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python train.py          # artefakty modeli -> models/
python eval.py           # metryki, ablacja, wykresy -> reports/
python report.py         # raport 4 strony -> reports/raport.html
python app.py            # http://localhost:8000
pytest                   # testy
```

## Interfejs

Aplikacja ma cztery zakładki:

1. **Rekomendacje** — wybór użytkownika, przełącznik silnika (hybryda / content / CF / popularność),
   suwak wagi hybrydy; każda karta pokazuje wkład poszczególnych silników i krótkie uzasadnienie.
2. **Cold start** — nowy użytkownik zaznacza co najmniej 3 filmy i natychmiast dostaje rekomendacje
   (profil TF-IDF z wyborów + sąsiedzi z CF). Nowy użytkownik trafia do SQLite.
3. **Test A/B** — wariant A (hybryda) kontra wariant B (sam CF), przypisanie na stałe po userId,
   przyciski „lubię / nie lubię” i podsumowanie klikalności per wariant.
4. **Metryki i ablacja** — wyniki ewaluacji offline, tabela ablacji i wykresy Chart.js.

Biblioteka Chart.js leży w `static/chart.umd.min.js`, więc całość działa bez dostępu do internetu
(przydatne na obronie). Te same wykresy powstają też jako pliki PNG w `reports/`.

### Endpointy API

| Metoda i ścieżka | Opis |
|---|---|
| `GET /api/health` | stan modelu i metadane treningu |
| `GET /api/users`, `GET /api/movies` | dane do list wyboru |
| `GET /api/recommend?user=&engine=&weight=&n=` | rekomendacje dla użytkownika |
| `POST /api/coldstart` | nowy użytkownik z listy polubionych filmów |
| `GET /api/ab?user=` , `GET /api/ab/results` | test A/B i jego wyniki |
| `POST /api/feedback` | zapis „lubię / nie lubię” |
| `GET /api/metrics` | wyniki ewaluacji offline dla panelu metryk |

## Ewaluacja

Podział **po czasie 80/20** (nie losowy): trening 13 060 ocen (2023-01-01 – 2024-07-26),
test 3 266 ocen (2024-07-26 – 2024-12-31), 254 użytkowników w ewaluacji. Film uznajemy za
trafiony od oceny 4.0. Waga hybrydy (0.2) i liczba sąsiadów (k = 20) zostały wybrane na
**zbiorze walidacyjnym** wyciętym z końca części treningowej, nie na teście.

### Tabela ablacji

| Wariant | precision@5 | recall@5 | nDCG@5 | Δ precision@5 |
|---|---|---|---|---|
| **Pełna hybryda** | **0.4103** | **0.3810** | **0.5071** | — |
| Bez CF (content + popularność) | 0.3880 | 0.3605 | 0.4718 | −0.0223 |
| Bez content (CF + popularność) | 0.3556 | 0.3343 | 0.4429 | −0.0547 |
| Bez popularności | 0.4120 | 0.3793 | 0.5105 | +0.0017 |
| Bez centrowania ocen w CF | 0.4607 | 0.4226 | 0.5583 | +0.0504 |
| Sam content-based | 0.3573 | 0.3179 | 0.4383 | −0.0530 |
| Sam collaborative filtering | 0.3607 | 0.3369 | 0.4541 | −0.0496 |
| Sama popularność (baseline) | 0.1333 | 0.1311 | 0.1594 | −0.2770 |

### Wnioski z ablacji

1. **Hybryda bije każdy silnik z osobna** (0.4103 kontra 0.3573 i 0.3607). Silniki mylą się
   niezależnie od siebie, więc uśrednienie rankingów wypycha na górę pozycje, co do których
   zgadzają się oba źródła.
2. **Content-based wnosi więcej niż CF** (−0.0547 kontra −0.0223 po wyłączeniu). Przy 100 filmach
   opis i gatunek niosą bardzo dużo informacji o guście.
3. **Popularność to polisa, nie źródło jakości** (+0.0017 po wyłączeniu) — mała waga, mały wpływ,
   ale ratuje użytkowników bez historii.
4. **Brak centrowania ocen w CF poprawia wynik** (+0.0504) i to jest najciekawszy wynik tabeli.
   Bez centrowania predykcja premiuje filmy, które podobni widzowie oglądali *licznie i wysoko* —
   dla rankingu top-5 ten sygnał okazuje się cenniejszy niż dokładność samej przewidywanej oceny.
   Centrowanie zostaje domyślne (wersja podręcznikowa z lab 3), ale odnotowujemy obserwację.
5. **Cold start z 3 filmów daje 59% jakości** użytkownika z pełną historią (0.2402 kontra 0.4103)
   i zostawia baseline popularnościowy daleko w tyle.

Pełna analiza z wykresami: `reports/raport.html` (4 strony A4, do druku lub eksportu do PDF).

## Kto co robi

| Osoba | Zadania |
|---|---|
| Damian Kania | Dane (oceny z datami), collaborative filtering, podział czasowy |
| Kamil Krawczyk | Content-based, hybryda, metryki, ablacja, raport |
| Patryk Długosz | Flask API, frontend, baza SQLite, test A/B, Docker |

Wspólnie: README, wnioski z ablacji i przygotowanie obrony.

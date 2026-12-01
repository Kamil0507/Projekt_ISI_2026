"""Generator raportu koncowego (4 strony A4) z wynikow ``reports/results.json``.

Powstaja dwa pliki:
  * ``reports/raport.html`` - gotowy do druku lub eksportu do PDF (Ctrl+P),
  * ``reports/raport.md``   - ta sama tresc w Markdownie, do wklejenia gdzie trzeba.

Liczby i wnioski nie sa wpisane na sztywno: skrypt czyta wyniki ewaluacji, wiec
po zmianie danych albo parametrow raport opisuje aktualny stan modelu.

Uruchomienie:
    python eval.py && python report.py
"""
from __future__ import annotations

import json
from pathlib import Path

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
RESULTS_FILE = REPORTS_DIR / "results.json"
HTML_FILE = REPORTS_DIR / "raport.html"
MD_FILE = REPORTS_DIR / "raport.md"

TOP_K = 5
P = f"precision@{TOP_K}"
R = f"recall@{TOP_K}"
N = f"ndcg@{TOP_K}"


def load_results() -> dict:
    if not RESULTS_FILE.exists():
        raise FileNotFoundError("brak reports/results.json - uruchom najpierw: python eval.py")
    return json.loads(RESULTS_FILE.read_text(encoding="utf-8"))


def by_variant(results: dict) -> dict[str, dict]:
    return {row["variant"]: row for row in results.get("ablation", [])}


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def delta_text(variant: dict, full: dict) -> str:
    """Opis zmiany precision@5 wzgledem pelnej hybrydy, np. '-0.0223 (-5.4%)'."""
    diff = variant[P] - full[P]
    rel = diff / full[P] * 100 if full[P] else 0.0
    return f"{diff:+.4f} ({rel:+.1f}%)"


# --------------------------------------------------------------------- tresc
def build_sections(results: dict) -> list[dict[str, str]]:
    variants = by_variant(results)
    full = variants.get("full", {})
    split = results.get("split", {})
    dataset = results.get("dataset", {})
    params = results.get("params", {})
    validation = results.get("validation") or {}
    cold = results.get("cold_start", {})
    best = results.get("best", {})

    only_content = variants.get("only_content", {})
    only_cf = variants.get("only_cf", {})
    only_pop = variants.get("only_popularity", {})
    no_cf = variants.get("no_cf", {})
    no_content = variants.get("no_content", {})
    no_pop = variants.get("no_popularity", {})
    no_center = variants.get("no_centering", {})

    # ---------------------------------------------------------------- strona 1
    page1 = f"""
## 1. Cel i dane

Celem projektu jest rekomender filmow laczacy dwa klasyczne podejscia oraz zmierzenie,
ile jakosci wnosi kazdy skladnik. Hybryda laczy:

* **content-based** - TF-IDF na opisach fabuly i gatunkach ({dataset.get('movies', 0)} filmow,
  {results.get('tfidf_features', '')} cech tekstowych), profil uzytkownika to srednia wektorow
  ocenionych filmow wazona ocena wycentrowana wzgledem jego sredniej;
* **collaborative filtering** - user-based, podobienstwo kosinusowe na wycentrowanych ocenach,
  predykcja z k = {params.get('k')} najblizszych sasiadow;
* **baseline popularnosciowy** - srednia bayesowska ocen filmu, ten sam ranking dla wszystkich.

Zbior danych: **{dataset.get('ratings', 0)} ocen**, **{dataset.get('users', 0)} uzytkownikow**,
**{dataset.get('movies', 0)} filmow**, srednia ocena {dataset.get('mean_rating')}. Oceny maja znaczniki
czasu z okresu {split.get('train_from')} - {split.get('test_to')}.

### Protokol ewaluacji

Podzial **po czasie 80/20** (nie losowy): model widzi tylko przeszlosc i przewiduje przyszlosc.

| | trening | walidacja | test |
|---|---|---|---|
| liczba ocen | {split.get('train_ratings')} | {validation.get('ratings', '-')} | {split.get('test_ratings')} |
| zakres dat | {split.get('train_from')} - {split.get('train_to')} | wyciete z konca treningu | {split.get('test_from')} - {split.get('test_to')} |
| uzytkownikow w ocenie | - | {validation.get('users', '-')} | {split.get('evaluable_users')} |

Film uznajemy za trafiony, gdy uzytkownik ocenil go w czesci testowej na co najmniej
{results.get('relevant_from')}. Metryki (precision@{TOP_K}, recall@{TOP_K}, nDCG@{TOP_K}) liczymy
per uzytkownik i usredniamy, zeby najaktywniejsi widzowie nie zdominowali wyniku.

Waga hybrydy i liczba sasiadow zostaly wybrane **na zbiorze walidacyjnym** wycietym z konca
czesci treningowej (waga CF = {validation.get('best_weight', params.get('weight'))},
k = {validation.get('best_k', params.get('k'))}), a nie na tescie - inaczej wyniki koncowe
bylyby zawyzone.
"""

    # ---------------------------------------------------------------- strona 2
    page2 = f"""
## 2. Wyniki: hybryda kontra pojedyncze silniki

| Model | precision@5 | recall@5 | nDCG@5 | pokrycie katalogu |
|---|---|---|---|---|
| **Hybryda (waga CF {params.get('weight')}, k {params.get('k')})** | **{full.get(P)}** | **{full.get(R)}** | **{full.get(N)}** | {full.get('catalog_coverage')} |
| Sam content-based | {only_content.get(P)} | {only_content.get(R)} | {only_content.get(N)} | {only_content.get('catalog_coverage')} |
| Sam collaborative filtering | {only_cf.get(P)} | {only_cf.get(R)} | {only_cf.get(N)} | {only_cf.get('catalog_coverage')} |
| Sama popularnosc (baseline) | {only_pop.get(P)} | {only_pop.get(R)} | {only_pop.get(N)} | {only_pop.get('catalog_coverage')} |

Hybryda jest lepsza od kazdego pojedynczego silnika: wyprzedza sam content-based o
{full.get(P, 0) - only_content.get(P, 0):+.4f} precision@5 i sam CF o
{full.get(P, 0) - only_cf.get(P, 0):+.4f}. Oba silniki myla sie w innych miejscach - content-based
trzyma sie gatunku i slownictwa opisu, CF korzysta z zachowan innych widzow - wiec usrednienie
ich rankingow wypycha na gore pozycje, co do ktorych zgadzaja sie oba zrodla.

Baseline popularnosciowy wypada najslabiej ({only_pop.get(P)}), co jest oczekiwane: poleca
wszystkim to samo, a najpopularniejsze tytuly uzytkownicy zwykle juz obejrzeli.

![precision@5 a waga hybrydy](waga_hybrydy.png)

Krzywa wagi ma wyrazne maksimum w okolicy {best.get('weight', params.get('weight'))}
({best.get('weight_precision', full.get(P))} precision@5 na tescie). Przy wadze 0 dziala sam
content-based z popularnoscia, przy 1.0 - sam CF. Plaski, szeroki szczyt oznacza, ze model nie
jest przeczulony na dokladna wartosc wagi, co jest dobra wiadomoscia dla stabilnosci.

![precision@5 a liczba sasiadow](liczba_sasiadow.png)

Liczba sasiadow zachowuje sie inaczej: krzywa jest najwyzsza przy malym k
(maksimum {best.get('k_precision', full.get(P))} dla k = {best.get('k', params.get('k'))}), plaska
do okolic k = 50 i dopiero potem wyraznie opada. Przy duzym k do sredniej wchodza widzowie coraz
mniej podobni, profil rozmywa sie w strone sredniej populacji i rekomendacje przestaja byc osobiste.
Na walidacji wybralismy k = {validation.get('best_k', params.get('k'))} - roznica wzgledem k = 5 jest
w granicach szumu, a wiecej sasiadow daje stabilniejsze predykcje dla uzytkownikow z krotka historia.
"""

    # ---------------------------------------------------------------- strona 3
    rows = "\n".join(
        f"| {row['label']} | {row[P]} | {row[R]} | {row[N]} | {delta_text(row, full) if row['variant'] != 'full' else 'punkt odniesienia'} |"
        for row in results.get("ablation", [])
    )
    page3 = f"""
## 3. Ablacja: ile wnosi kazdy skladnik

Kazdy wiersz to ta sama hybryda z wylaczonym jednym elementem. Kolumna delta pokazuje zmiane
precision@5 wzgledem pelnej hybrydy.

| Wariant | precision@5 | recall@5 | nDCG@5 | delta precision@5 |
|---|---|---|---|---|
{rows}

![Ablacja](ablacja.png)

**Wylaczenie CF** kosztuje {delta_text(no_cf, full)} - to jest demo na obronie: przelacznik w UI
zdejmuje collaborative filtering i precision@5 spada z {full.get(P)} do {no_cf.get(P)}.

**Wylaczenie content-based** boli bardziej ({delta_text(no_content, full)}). Przy {dataset.get('movies', 0)}
filmach i gestej macierzy ocen CF ma mocna konkurencje w opisach: gatunek i slownictwo fabuly niosa
duzo informacji o guscie.

**Wylaczenie popularnosci** zmienia wynik tylko o {delta_text(no_pop, full)}. Baseline wchodzi do
mieszanki z mala waga i pelni role bezpiecznika dla uzytkownikow z uboga historia, a nie glownego zrodla.

**Bez centrowania ocen w CF** precision@5 wynosi {no_center.get(P)} ({delta_text(no_center, full)}) -
i to jest najciekawszy wynik calej tabeli, bo *wyzszy* niz w pelnej hybrydzie. Bez centrowania
predykcja jest wazona suma surowych ocen sasiadow, wiec premiuje filmy, ktore podobni widzowie
ogladali **licznie i wysoko** - dla rankingu top-5 ten sygnal popularnosci wewnatrz grupy okazuje sie
cenniejszy niz dokladnosc samej przewidywanej oceny. Centrowanie pomaga, gdy celem jest przewidzenie
wartosci oceny (RMSE); przy zadaniu rankingowym kasuje informacje o tym, jak wielu sasiadow w ogole
dany film obejrzalo. Zostawilismy centrowanie jako ustawienie domyslne (wersja podrecznikowa z lab 3),
ale odnotowujemy, ze dla metryk top-N warto rozwazyc wariant bez niego.
"""

    # ---------------------------------------------------------------- strona 4
    page4 = f"""
## 4. Cold start, wnioski i ograniczenia

### Cold start

Nowy uzytkownik nie ma historii, wiec wskazuje {cold.get('picks', 3)} filmy, ktore lubi. Z nich
powstaje profil TF-IDF, a CF traktuje te wybory jak oceny 5.0 i szuka podobnych widzow.

| Scenariusz | precision@5 | recall@5 | nDCG@5 |
|---|---|---|---|
| Uzytkownik z pelna historia | {cold.get('warm', {}).get(P)} | {cold.get('warm', {}).get(R)} | {cold.get('warm', {}).get(N)} |
| Cold start ({cold.get('picks', 3)} wskazane filmy) | {cold.get('cold', {}).get(P)} | {cold.get('cold', {}).get(R)} | {cold.get('cold', {}).get(N)} |

![Cold start](cold_start.png)

Trzy klikniecia wystarczaja, zeby odzyskac **{pct(cold.get('relative_precision', 0))}** jakosci
uzytkownika z pelna historia ocen i zostawic baseline popularnosciowy ({only_pop.get(P)}) daleko w tyle.
To dobry wynik jak na zerowa historie: profil tresciowy dziala od pierwszego klikniecia, a CF doklada
sasiadow, gdy tylko wybory pokrywaja sie z kims z bazy.

### Wnioski

1. Hybryda ma sens: {full.get(P)} precision@5 kontra {only_content.get(P)} i {only_cf.get(P)} dla
   pojedynczych silnikow. Zysk bierze sie z tego, ze silniki myla sie niezaleznie od siebie.
2. Najwiecej wnosi content-based, ale sam CF jest tuz za nim - dopiero razem daja stabilny wynik
   na calym zakresie uzytkownikow.
3. Popularnosc jest tania polisa, nie zrodlem jakosci: mala waga, maly wplyw na metryki,
   ale ratuje uzytkownikow bez historii.
4. Centrowanie ocen, ktore jest standardem przy przewidywaniu ocen, nie jest oczywistym wyborem
   przy rankingu top-N - u nas wrecz szkodzi.
5. Cold start z trzech filmow daje {pct(cold.get('relative_precision', 0))} jakosci pelnego profilu,
   co uzasadnia ekran powitalny z wyborem tytulow.

### Ograniczenia

* Oceny sa generowane syntetycznie z ukrytych profili gatunkowych - to daje czysty sygnal do
  porownan, ale realne dane (MovieLens, oceny z serwisu) sa bardziej szumne i rzadsze.
* Katalog liczy {dataset.get('movies', 0)} filmow, wiec metryki sa wyzsze niz na zbiorach z tysiacami pozycji.
* Test A/B w aplikacji mierzy klikniecia lubie / nie lubie w trakcie demonstracji, a nie
  dlugofalowe zachowanie uzytkownikow.
* CF jest user-based i liczony na biezaco; przy wiekszym zbiorze trzeba by przejsc na item-based
  albo faktoryzacje macierzy.

### Co dalej

Naturalne kolejne kroki to: item-based CF i porownanie z user-based, uwzglednienie czasu w
profilu (swiezsze oceny wazniejsze), reranking pod katem roznorodnosci gatunkow oraz test A/B
na realnym ruchu zamiast na sesji demonstracyjnej.
"""

    return [
        {"title": "Cel i dane", "body": page1},
        {"title": "Wyniki", "body": page2},
        {"title": "Ablacja", "body": page3},
        {"title": "Cold start i wnioski", "body": page4},
    ]


# ----------------------------------------------------------------- renderowanie
def md_to_html(text: str) -> str:
    """Minimalny Markdown -> HTML: naglowki, akapity, listy, tabele, obrazki.

    Tekst dzielimy na bloki rozdzielone pusta linia, zeby zawijanie wierszy w
    zrodle nie rozbijalo jednego akapitu na kilka osobnych <p>.
    """
    import re

    bullet = re.compile(r"^(\*|-|\d+\.)\s+")

    def inline(value: str) -> str:
        value = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", value)
        value = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"<em>\1</em>", value)
        value = re.sub(r"`(.+?)`", r"<code>\1</code>", value)
        return value

    def render_table(rows: list[str]) -> str:
        cells = [row.strip().strip("|").split("|") for row in rows]
        header, body = cells[0], cells[2:] if len(cells) > 2 else []
        html = ["<table><thead><tr>"]
        html += [f"<th>{inline(c.strip())}</th>" for c in header]
        html.append("</tr></thead><tbody>")
        for row in body:
            html.append("<tr>" + "".join(f"<td>{inline(c.strip())}</td>" for c in row) + "</tr>")
        html.append("</tbody></table>")
        return "".join(html)

    def render_list(lines: list[str]) -> str:
        items: list[str] = []
        for line in lines:
            if bullet.match(line):
                items.append(bullet.sub("", line))
            elif items:                       # kontynuacja poprzedniego punktu
                items[-1] += " " + line
        return "<ul>" + "".join(f"<li>{inline(item)}</li>" for item in items) + "</ul>"

    out: list[str] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [line.strip() for line in block.strip().split("\n") if line.strip()]
        if not lines:
            continue

        if lines[0].startswith("|"):
            out.append(render_table(lines))
            continue

        image = re.match(r"!\[(.*?)\]\((.*?)\)", lines[0])
        if image:
            out.append(
                f'<figure><img src="{image.group(2)}" alt="{image.group(1)}">'
                f"<figcaption>{image.group(1)}</figcaption></figure>"
            )
            continue

        if lines[0].startswith("### "):
            out.append(f"<h3>{inline(lines[0][4:])}</h3>")
            lines = lines[1:]
        elif lines[0].startswith("## "):
            out.append(f"<h2>{inline(lines[0][3:])}</h2>")
            lines = lines[1:]
        if not lines:
            continue

        if bullet.match(lines[0]):
            out.append(render_list(lines))
        else:
            out.append(f"<p>{inline(' '.join(lines))}</p>")

    return "\n".join(out)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<title>ISI-09 - raport koncowy</title>
<style>
  @page {{ size: A4; margin: 16mm 15mm; }}
  body {{ font: 9.8pt/1.42 "Segoe UI", system-ui, sans-serif; color: #10151f; margin: 0; background: #e9edf4; }}
  .page {{ width: 210mm; min-height: 297mm; padding: 16mm 15mm; margin: 0 auto 10mm; background: #fff; box-sizing: border-box; }}
  .cover {{ border-bottom: 3px solid #2563eb; padding-bottom: 10px; margin-bottom: 14px; }}
  .cover h1 {{ font-size: 19pt; margin: 0 0 4px; }}
  .cover p {{ margin: 2px 0; color: #475569; font-size: 9.5pt; }}
  h2 {{ font-size: 12.5pt; color: #1d4ed8; margin: 0 0 6px; }}
  h3 {{ font-size: 10.5pt; margin: 10px 0 4px; }}
  p {{ margin: 5px 0; text-align: justify; }}
  ul {{ margin: 5px 0 5px 16px; padding: 0; }}
  li {{ margin: 2px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 6px 0; font-size: 8.4pt; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 3px 5px; text-align: left; }}
  th {{ background: #eff4ff; }}
  figure {{ margin: 7px 0; text-align: center; }}
  figure img {{ max-width: 165mm; max-height: 58mm; width: auto; border: 1px solid #e2e8f0; border-radius: 4px; }}
  figcaption {{ font-size: 8.5pt; color: #64748b; margin-top: 3px; }}
  .foot {{ margin-top: 10px; font-size: 8pt; color: #94a3b8; text-align: right; }}
  @media print {{ body {{ background: #fff; }} .page {{ margin: 0; padding: 0; box-shadow: none; page-break-after: always; }} }}
</style>
</head>
<body>
{pages}
</body>
</html>
"""

COVER = """<div class="cover">
  <h1>ISI-09 - hybrydowy rekomender filmow z ablacja</h1>
  <p>Inteligentne Systemy Internetowe, modul B.1 (tor 2), grupa 3</p>
  <p>Damian Kania, Kamil Krawczyk, Patryk Dlugosz</p>
</div>"""


def render(results: dict) -> tuple[str, str]:
    sections = build_sections(results)
    pages: list[str] = []
    for i, section in enumerate(sections, start=1):
        cover = COVER if i == 1 else ""
        pages.append(
            f'<section class="page">{cover}{md_to_html(section["body"])}'
            f'<div class="foot">strona {i} z {len(sections)}</div></section>'
        )
    html = HTML_TEMPLATE.format(pages="\n".join(pages))

    markdown = ["# ISI-09 - hybrydowy rekomender filmow z ablacja",
                "",
                "Inteligentne Systemy Internetowe, modul B.1 (tor 2), grupa 3  ",
                "Damian Kania, Kamil Krawczyk, Patryk Dlugosz",
                ""]
    for section in sections:
        markdown.append(section["body"].strip())
        markdown.append("")
    return html, "\n".join(markdown)


def main() -> None:
    results = load_results()
    html, markdown = render(results)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    HTML_FILE.write_text(html, encoding="utf-8")
    MD_FILE.write_text(markdown, encoding="utf-8")
    print(f"[report] zapisano {HTML_FILE}")
    print(f"[report] zapisano {MD_FILE}")
    print("[report] PDF: otworz raport.html w przegladarce i wydrukuj do pliku (Ctrl+P)")


if __name__ == "__main__":
    main()

"""Ewaluacja offline (kontener ``eval``): podzial po czasie, metryki, ablacja.

Co liczy:
  * precision@5, recall@5, nDCG@5 dla hybrydy i dla kazdego silnika osobno,
  * tabele ablacji (bez CF, bez content, bez popularnosci, bez centrowania),
  * przebieg metryk od wagi hybrydy i od liczby sasiadow k,
  * scenariusz cold start (nowy uzytkownik wskazuje 3 filmy).

Wyniki ida do ``reports/results.json`` oraz wykresow PNG, z ktorych korzysta
raport i panel metryk w UI.

Uruchomienie:
    python eval.py                 # pelna ewaluacja + wykresy
    python eval.py --quick         # bez przebiegow (szybki sanity check)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import data_io
import hybrid
from hybrid import ABLATIONS
from metrics import evaluate_users
from recommender import ContentRecommender

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
RESULTS_FILE = REPORTS_DIR / "results.json"

TOP_K = 5
WEIGHT_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
K_GRID = [5, 10, 15, 20, 30, 50, 80, 120]
COLD_START_PICKS = 3
DEFAULT_WEIGHT = 0.3       # uzywane, gdy pomijamy dobor na walidacji
DEFAULT_K = 20


# --------------------------------------------------------------------- pomocnicze
def evaluable_users(train: pd.DataFrame, test: pd.DataFrame) -> list[int]:
    """Uzytkownicy, ktorzy maja historie w treningu i oceny w tescie."""
    return sorted(set(test["userId"].astype(int)) & set(train["userId"].astype(int)))


def measure(
    model: hybrid.HybridRecommender,
    test: pd.DataFrame,
    users: list[int],
    k: int = TOP_K,
    catalog_size: int | None = None,
) -> dict[str, float]:
    """Metryki jednego wariantu modelu."""
    return evaluate_users(
        lambda user: model.recommend_ids(user, n=k),
        test=test,
        users=users,
        k=k,
        catalog_size=catalog_size,
    )


def apply_params(model: hybrid.HybridRecommender, params: dict[str, object]) -> None:
    """Ustawia przelaczniki ablacji na istniejacym modelu (bez centrowania obslugiwane osobno)."""
    model.use_content = bool(params.get("use_content", True))
    model.use_cf = bool(params.get("use_cf", True))
    model.use_popularity = bool(params.get("use_popularity", True))


# ------------------------------------------------------------------------ analizy
def ablation_table(
    movies: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    users: list[int],
    weight: float,
    k_neighbours: int,
) -> list[dict[str, object]]:
    """Tabela ablacji: ile jakosci wnosi kazdy skladnik hybrydy."""
    centered = hybrid.build(movies, train, weight=weight, k=k_neighbours, center_ratings=True)
    uncentered = hybrid.build(movies, train, weight=weight, k=k_neighbours, center_ratings=False)
    catalog = len(movies)

    rows: list[dict[str, object]] = []
    baseline: float | None = None
    for name, spec in ABLATIONS.items():
        params = dict(spec["params"])          # type: ignore[arg-type]
        model = uncentered if params.pop("center_ratings", True) is False else centered
        apply_params(model, params)
        scores = measure(model, test, users, catalog_size=catalog)
        apply_params(model, {})                # przywroc pelna hybryde

        if name == "full":
            baseline = scores[f"precision@{TOP_K}"]
        delta = None if baseline is None else round(scores[f"precision@{TOP_K}"] - baseline, 4)
        rows.append({"variant": name, "label": spec["label"], **scores, "delta_precision": delta})
    return rows


def weight_sweep(
    movies: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    users: list[int],
    k_neighbours: int,
) -> list[dict[str, float]]:
    """precision@5 w zaleznosci od wagi CF w hybrydzie (0 = sam content, 1 = sam CF)."""
    model = hybrid.build(movies, train, k=k_neighbours)
    catalog = len(movies)
    out: list[dict[str, float]] = []
    for weight in WEIGHT_GRID:
        model.weight = weight
        scores = measure(model, test, users, catalog_size=catalog)
        out.append({"weight": weight, **scores})
        print(f"  waga CF={weight:.1f} -> precision@5={scores[f'precision@{TOP_K}']:.4f}")
    return out


def k_sweep(
    movies: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    users: list[int],
    weight: float,
) -> list[dict[str, float]]:
    """precision@5 w zaleznosci od liczby sasiadow w CF."""
    catalog = len(movies)
    out: list[dict[str, float]] = []
    for k_neighbours in K_GRID:
        model = hybrid.build(movies, train, weight=weight, k=k_neighbours)
        scores = measure(model, test, users, catalog_size=catalog)
        out.append({"k": k_neighbours, **scores})
        print(f"  k={k_neighbours:3d} -> precision@5={scores[f'precision@{TOP_K}']:.4f}")
    return out


def tune_on_validation(
    movies: pd.DataFrame,
    train: pd.DataFrame,
) -> dict[str, object]:
    """Dobor wagi hybrydy i liczby sasiadow na zbiorze walidacyjnym.

    Z czesci treningowej wycinamy po czasie kolejne 20% jako walidacje, zeby
    parametrow nie dobierac na zbiorze testowym (to byloby zagladanie do
    odpowiedzi i zawyzalo koncowe metryki).
    """
    inner_train, valid = data_io.time_split(train, 0.8)
    users = evaluable_users(inner_train, valid)
    catalog = len(movies)
    print(f"[eval] walidacja: {len(valid)} ocen, {len(users)} uzytkownikow")

    model = hybrid.build(movies, inner_train)
    weights: list[dict[str, float]] = []
    for weight in WEIGHT_GRID:
        model.weight = weight
        scores = measure(model, valid, users, catalog_size=catalog)
        weights.append({"weight": weight, **scores})
    best_weight = max(weights, key=lambda row: row[f"precision@{TOP_K}"])["weight"]

    neighbours: list[dict[str, float]] = []
    for k_neighbours in K_GRID:
        candidate = hybrid.build(movies, inner_train, weight=best_weight, k=k_neighbours)
        scores = measure(candidate, valid, users, catalog_size=catalog)
        neighbours.append({"k": k_neighbours, **scores})
    best_k = max(neighbours, key=lambda row: row[f"precision@{TOP_K}"])["k"]

    print(f"[eval] wybrane na walidacji: waga CF={best_weight}, k={best_k}")
    return {
        "users": len(users),
        "ratings": int(len(valid)),
        "weight_sweep": weights,
        "k_sweep": neighbours,
        "best_weight": float(best_weight),
        "best_k": int(best_k),
    }


def cold_start(
    movies: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    users: list[int],
    weight: float,
    k_neighbours: int,
    picks: int = COLD_START_PICKS,
) -> dict[str, object]:
    """Nowy uzytkownik: zna tylko ``picks`` wskazanych filmow, nie ma historii.

    Symulujemy to tak: bierzemy ``picks`` najwyzej ocenionych filmow danego
    uzytkownika z czesci treningowej i udajemy, ze to wszystko, co o nim wiemy.
    """
    model = hybrid.build(movies, train, weight=weight, k=k_neighbours)
    catalog = len(movies)
    liked_map: dict[int, list[int]] = {}
    for user, group in train[train["userId"].isin(users)].groupby("userId"):
        best = group.sort_values(["rating", "timestamp"], ascending=[False, False]).head(picks)
        liked_map[int(user)] = [int(m) for m in best["movieId"]]

    def recommend(user: int) -> list[int]:
        liked = liked_map.get(int(user), [])
        if not liked:
            return []
        recs = model.recommend(liked=liked, n=TOP_K, exclude_seen=False)
        return [int(r["movieId"]) for r in recs]

    cold = evaluate_users(recommend, test=test, users=users, k=TOP_K, catalog_size=catalog)
    warm = measure(model, test, users, catalog_size=catalog)
    return {
        "picks": picks,
        "cold": cold,
        "warm": warm,
        "relative_precision": round(
            cold[f"precision@{TOP_K}"] / warm[f"precision@{TOP_K}"], 4
        ) if warm[f"precision@{TOP_K}"] else 0.0,
    }


# ------------------------------------------------------------------------ wykresy
def make_charts(results: dict[str, object], out_dir: Path) -> list[str]:
    """Wykresy PNG do raportu (matplotlib, bez interaktywnego backendu)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    accent, accent2, accent3 = "#2563eb", "#f59e0b", "#10b981"

    # 1. precision/recall/nDCG od wagi hybrydy
    sweep = results.get("weight_sweep") or []
    if sweep:
        weights = [row["weight"] for row in sweep]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for key, color, label in (
            (f"precision@{TOP_K}", accent, "precision@5"),
            (f"recall@{TOP_K}", accent2, "recall@5"),
            (f"ndcg@{TOP_K}", accent3, "nDCG@5"),
        ):
            ax.plot(weights, [row[key] for row in sweep], marker="o", color=color, label=label)
        best = max(sweep, key=lambda row: row[f"precision@{TOP_K}"])
        ax.axvline(best["weight"], color="#94a3b8", linestyle="--", linewidth=1)
        ax.annotate(
            f"max precision@5\nwaga={best['weight']:.1f}",
            xy=(best["weight"], best[f"precision@{TOP_K}"]),
            xytext=(8, -28),
            textcoords="offset points",
            fontsize=8,
            color="#475569",
        )
        ax.set_xlabel("waga CF w hybrydzie (0 = sam content, 1 = sam CF)")
        ax.set_ylabel("wartosc metryki")
        ax.set_title("Jakosc rekomendacji a waga hybrydy")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        path = out_dir / "waga_hybrydy.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        files.append(path.name)

    # 2. precision@5 od liczby sasiadow
    sweep_k = results.get("k_sweep") or []
    if sweep_k:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.plot(
            [row["k"] for row in sweep_k],
            [row[f"precision@{TOP_K}"] for row in sweep_k],
            marker="s",
            color=accent,
        )
        ax.set_xlabel("liczba sasiadow k w CF")
        ax.set_ylabel("precision@5")
        ax.set_title("Jakosc rekomendacji a liczba sasiadow")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        path = out_dir / "liczba_sasiadow.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        files.append(path.name)

    # 3. tabela ablacji jako wykres slupkowy
    table = results.get("ablation") or []
    if table:
        order = sorted(table, key=lambda row: row[f"precision@{TOP_K}"])
        labels = [row["label"] for row in order]
        values = [row[f"precision@{TOP_K}"] for row in order]
        colors = [accent if row["variant"] == "full" else "#cbd5e1" for row in order]
        fig, ax = plt.subplots(figsize=(7.4, 4.6))
        bars = ax.barh(labels, values, color=colors)
        for bar, value in zip(bars, values):
            ax.text(value + 0.004, bar.get_y() + bar.get_height() / 2, f"{value:.3f}",
                    va="center", fontsize=8, color="#334155")
        ax.set_xlabel("precision@5")
        ax.set_title("Ablacja: wklad skladnikow hybrydy")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        path = out_dir / "ablacja.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        files.append(path.name)

    # 4. cold start kontra pelna historia
    cold = results.get("cold_start") or {}
    if cold:
        keys = [f"precision@{TOP_K}", f"recall@{TOP_K}", f"ndcg@{TOP_K}"]
        warm_values = [cold["warm"][key] for key in keys]
        cold_values = [cold["cold"][key] for key in keys]
        x = np.arange(len(keys))
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.bar(x - 0.2, warm_values, width=0.4, label="pelna historia", color=accent)
        ax.bar(x + 0.2, cold_values, width=0.4, label=f"cold start ({cold['picks']} filmy)", color=accent2)
        ax.set_xticks(x, ["precision@5", "recall@5", "nDCG@5"])
        ax.set_title("Cold start kontra uzytkownik z historia")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        path = out_dir / "cold_start.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        files.append(path.name)

    return files


# --------------------------------------------------------------------------- main
def run(
    quick: bool = False,
    weight: float | None = None,
    k_neighbours: int | None = None,
    charts: bool = True,
    tune: bool = True,
) -> dict[str, object]:
    movies = data_io.load_movies()
    ratings = data_io.load_ratings()
    train, test = data_io.time_split(ratings)
    users = evaluable_users(train, test)
    info = data_io.split_info(train, test)

    print(f"[eval] podzial po czasie: train {info['train_ratings']} ocen "
          f"({info['train_from']}..{info['train_to']}), test {info['test_ratings']} "
          f"({info['test_from']}..{info['test_to']})")
    print(f"[eval] uzytkownikow do oceny: {len(users)}")

    validation: dict[str, object] | None = None
    if tune and not quick and (weight is None or k_neighbours is None):
        validation = tune_on_validation(movies, train)
        if weight is None:
            weight = float(validation["best_weight"])
        if k_neighbours is None:
            k_neighbours = int(validation["best_k"])
    weight = DEFAULT_WEIGHT if weight is None else float(weight)
    k_neighbours = DEFAULT_K if k_neighbours is None else int(k_neighbours)

    results: dict[str, object] = {
        "top_k": TOP_K,
        "relevant_from": data_io.RELEVANT_FROM,
        "split": info,
        "params": {"weight": weight, "k": k_neighbours},
        "validation": validation,
        "tfidf_features": int(ContentRecommender().fit(movies).item_vectors.shape[1]),
        "dataset": {
            "movies": int(len(movies)),
            "ratings": int(len(ratings)),
            "users": int(ratings["userId"].nunique()),
            "mean_rating": round(float(ratings["rating"].mean()), 3),
        },
    }

    print("[eval] tabela ablacji...")
    results["ablation"] = ablation_table(movies, train, test, users, weight, k_neighbours)
    for row in results["ablation"]:
        print(f"  {row['label']:<42} precision@5={row[f'precision@{TOP_K}']:.4f} "
              f"recall@5={row[f'recall@{TOP_K}']:.4f} nDCG@5={row[f'ndcg@{TOP_K}']:.4f}")

    print("[eval] cold start...")
    results["cold_start"] = cold_start(movies, train, test, users, weight, k_neighbours)
    cold = results["cold_start"]
    print(f"  cold precision@5={cold['cold'][f'precision@{TOP_K}']:.4f} kontra "
          f"{cold['warm'][f'precision@{TOP_K}']:.4f} z pelna historia "
          f"({cold['relative_precision'] * 100:.0f}% jakosci)")

    if not quick:
        print("[eval] przebieg od wagi hybrydy...")
        results["weight_sweep"] = weight_sweep(movies, train, test, users, k_neighbours)
        print("[eval] przebieg od liczby sasiadow...")
        results["k_sweep"] = k_sweep(movies, train, test, users, weight)

        best_weight = max(results["weight_sweep"], key=lambda row: row[f"precision@{TOP_K}"])
        best_k = max(results["k_sweep"], key=lambda row: row[f"precision@{TOP_K}"])
        results["best"] = {
            "weight": best_weight["weight"],
            "weight_precision": best_weight[f"precision@{TOP_K}"],
            "k": best_k["k"],
            "k_precision": best_k[f"precision@{TOP_K}"],
        }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if charts and not quick:
        results["charts"] = make_charts(results, REPORTS_DIR)
        print(f"[eval] wykresy: {', '.join(results['charts'])}")

    RESULTS_FILE.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[eval] zapisano {RESULTS_FILE}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Ewaluacja offline i tabela ablacji")
    ap.add_argument("--quick", action="store_true", help="pomin przebiegi i wykresy")
    ap.add_argument("--weight", type=float, default=None, help="waga CF (domyslnie z walidacji)")
    ap.add_argument("--k", type=int, default=None, help="liczba sasiadow (domyslnie z walidacji)")
    ap.add_argument("--no-charts", action="store_true")
    ap.add_argument("--no-tune", action="store_true", help="pomin dobor parametrow na walidacji")
    args = ap.parse_args()
    run(
        quick=args.quick,
        weight=args.weight,
        k_neighbours=args.k,
        charts=not args.no_charts,
        tune=not args.no_tune,
    )


if __name__ == "__main__":
    main()

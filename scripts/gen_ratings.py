"""Generator syntetycznych ocen (data/ratings.csv).

Oceny powstaja z ukrytych profilow gustu uzytkownikow, dzieki czemu:
  * istnieje realny sygnal wspolpracy (user-based CF ma czego sie uczyc),
  * opisy i gatunki filmow koreluja z ocenami (content-based tez dziala),
  * aktywnosc jest rozlozona w czasie, wiec podzial 80/20 po czasie ma sens.

Uruchomienie:
    python scripts/gen_ratings.py --users 400 --seed 42
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
START = datetime(2023, 1, 1, tzinfo=timezone.utc)
END = datetime(2024, 12, 31, tzinfo=timezone.utc)

# Archetypy widzow: wagi gatunkow, z ktorych losujemy gusta uzytkownikow.
ARCHETYPES: dict[str, dict[str, float]] = {
    "kino_akcji": {"Akcja": 1.5, "Thriller": 0.9, "Przygodowy": 0.8, "Sci-Fi": 0.5, "Dramat": -0.3, "Romans": -0.8},
    "sci_fi_fan": {"Sci-Fi": 1.6, "Fantasy": 0.7, "Przygodowy": 0.6, "Thriller": 0.4, "Muzyczny": -0.6, "Sportowy": -0.5},
    "kino_ambitne": {"Dramat": 1.4, "Biograficzny": 1.0, "Wojenny": 0.8, "Kryminal": 0.4, "Animacja": -0.5, "Horror": -0.9},
    "rozrywka": {"Komedia": 1.5, "Romans": 0.9, "Animacja": 0.8, "Muzyczny": 0.6, "Wojenny": -0.7, "Horror": -0.6},
    "mocne_kino": {"Horror": 1.5, "Thriller": 1.0, "Kryminal": 0.7, "Sci-Fi": 0.3, "Animacja": -0.9, "Romans": -0.7},
    "rodzinne": {"Animacja": 1.6, "Przygodowy": 0.9, "Fantasy": 0.8, "Komedia": 0.7, "Horror": -1.4, "Wojenny": -0.8},
}


def load_movies() -> tuple[list[int], list[list[str]], list[str]]:
    ids: list[int] = []
    genres: list[list[str]] = []
    with open(DATA / "movies.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ids.append(int(row["movieId"]))
            genres.append(row["genres"].split("|"))
    vocab = sorted({g for gs in genres for g in gs})
    return ids, genres, vocab


def main() -> None:
    ap = argparse.ArgumentParser(description="Generuje data/ratings.csv")
    ap.add_argument("--users", type=int, default=400)
    ap.add_argument("--min-ratings", type=int, default=22)
    ap.add_argument("--max-ratings", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(DATA / "ratings.csv"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    movie_ids, movie_genres, vocab = load_movies()
    gidx = {g: i for i, g in enumerate(vocab)}
    n_movies, n_genres = len(movie_ids), len(vocab)

    # macierz film x gatunek (znormalizowana, by filmy z wieloma gatunkami nie dominowaly)
    G = np.zeros((n_movies, n_genres))
    for i, gs in enumerate(movie_genres):
        for g in gs:
            G[i, gidx[g]] = 1.0
    G /= np.maximum(G.sum(axis=1, keepdims=True), 1.0)

    # wrodzona jakosc filmu i jego popularnosc (dlugi ogon)
    quality = rng.normal(0.0, 0.45, n_movies)
    popularity = rng.pareto(1.3, n_movies) + 0.25
    popularity /= popularity.sum()

    arch_names = list(ARCHETYPES)
    rows: list[tuple[int, int, float, int]] = []
    span = int((END - START).total_seconds())

    for user in range(1, args.users + 1):
        # gust = mieszanka dwoch archetypow + szum
        a, b = rng.choice(len(arch_names), size=2, replace=False)
        mix = rng.uniform(0.55, 0.9)
        taste = np.zeros(n_genres)
        for name, weight in ((arch_names[a], mix), (arch_names[b], 1 - mix)):
            for g, w in ARCHETYPES[name].items():
                taste[gidx[g]] += weight * w
        taste += rng.normal(0.0, 0.25, n_genres)

        user_bias = rng.normal(0.0, 0.42)          # jeden ocenia surowo, inny hojnie
        affinity = 1.9 * (G @ taste)               # jak bardzo uzytkownik lubi dany film

        # wybor filmow: popularnosc + wlasny gust (ludzie ogladaja to, co ich ciekawi)
        pick = np.exp(2.4 * affinity) * (popularity ** 0.6)
        pick /= pick.sum()
        k = int(rng.integers(args.min_ratings, args.max_ratings + 1))
        chosen = rng.choice(n_movies, size=min(k, n_movies), replace=False, p=pick)

        # aktywnosc rozlozona w czasie: 2-4 sesje w ciagu dwoch lat
        sessions = int(rng.integers(2, 5))
        centers = np.sort(rng.uniform(0.03, 0.97, sessions))
        for i in chosen:
            c = centers[int(rng.integers(0, sessions))]
            frac = float(np.clip(rng.normal(c, 0.045), 0.0, 1.0))
            ts = int((START.timestamp() + frac * span))

            score = 2.95 + affinity[i] + quality[i] + user_bias + rng.normal(0.0, 0.65)
            rating = float(np.clip(np.round(score * 2) / 2, 1.0, 5.0))
            rows.append((user, movie_ids[i], rating, ts))

    rows.sort(key=lambda r: (r[3], r[0]))
    out = Path(args.out)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh)
        writer.writerow(["userId", "movieId", "rating", "timestamp"])
        for user, movie, rating, ts in rows:
            writer.writerow([user, movie, f"{rating:.1f}", ts])

    vals = np.array([r[2] for r in rows])
    print(f"zapisano {out} - {len(rows)} ocen, {args.users} uzytkownikow, {n_movies} filmow")
    print(f"srednia ocena {vals.mean():.2f}, odchylenie {vals.std():.2f}")
    print(f"zakres czasu: {START.date()} .. {END.date()}")


if __name__ == "__main__":
    main()

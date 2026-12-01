"""Budowa artefaktow modeli (kontener ``train``).

Trening jest oddzielony od serwowania: ten skrypt raz liczy TF-IDF, macierz
ocen i podobienstwa, a Flask API tylko wczytuje gotowy plik i odpowiada na
zapytania. Dzieki temu restart API jest natychmiastowy.

Uruchomienie:
    python train.py                # model na wszystkich ocenach (serwowanie)
    python train.py --train-only   # model na 80% najstarszych ocen (do eval)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib

import data_io
from collaborative import UserBasedCF
from popularity import PopularityRecommender
from recommender import ContentRecommender

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODEL_FILE = MODELS_DIR / "model.joblib"
META_FILE = MODELS_DIR / "meta.json"


def train(
    k: int = 20,
    weight: float = 0.2,
    popularity_weight: float = 0.10,
    center: bool = True,
    train_only: bool = False,
    out: Path = MODEL_FILE,
) -> dict[str, object]:
    """Buduje i zapisuje artefakty; zwraca metadane treningu."""
    started = time.time()
    movies = data_io.load_movies()
    ratings = data_io.load_ratings()

    if train_only:
        ratings, _ = data_io.time_split(ratings)

    movie_ids = movies["movieId"].to_numpy(dtype=int)
    print(f"[train] {len(movies)} filmow, {len(ratings)} ocen, {ratings['userId'].nunique()} uzytkownikow")

    print("[train] content-based: TF-IDF na opisach i gatunkach...")
    content = ContentRecommender().fit(movies, ratings)

    print(f"[train] collaborative filtering: macierz ocen i podobienstwa (k={k}, centrowanie={center})...")
    cf = UserBasedCF(k=k, center=center).fit(ratings, movie_ids)

    print("[train] baseline popularnosciowy...")
    popularity = PopularityRecommender().fit(ratings, movie_ids)

    meta = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_only": train_only,
        "movies": int(len(movies)),
        "ratings": int(len(ratings)),
        "users": int(ratings["userId"].nunique()),
        "tfidf_features": int(content.item_vectors.shape[1]),
        "k": k,
        "weight": weight,
        "popularity_weight": popularity_weight,
        "center": center,
        "seconds": round(time.time() - started, 2),
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "movies": movies,
            "content": content,
            "cf": cf,
            "popularity": popularity,
            "defaults": {"weight": weight, "popularity_weight": popularity_weight, "k": k},
            "meta": meta,
        },
        out,
        compress=3,
    )
    META_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[train] zapisano {out} ({out.stat().st_size / 1024:.0f} kB) w {meta['seconds']}s")
    return meta


def load_model(path: Path | str = MODEL_FILE) -> dict[str, object]:
    """Wczytuje artefakty; podpowiada, co zrobic, gdy ich nie ma."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"brak artefaktow {path} - uruchom najpierw: python train.py")
    return joblib.load(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Trenuje i zapisuje artefakty modeli")
    ap.add_argument("--k", type=int, default=20, help="liczba sasiadow w CF")
    ap.add_argument("--weight", type=float, default=0.2, help="domyslna waga CF w hybrydzie (wybrana na walidacji)")
    ap.add_argument("--popularity-weight", type=float, default=0.10)
    ap.add_argument("--no-center", action="store_true", help="wylacza centrowanie ocen w CF")
    ap.add_argument("--train-only", action="store_true", help="trenuj tylko na czesci treningowej (80%%)")
    ap.add_argument("--out", default=str(MODEL_FILE))
    args = ap.parse_args()

    train(
        k=args.k,
        weight=args.weight,
        popularity_weight=args.popularity_weight,
        center=not args.no_center,
        train_only=args.train_only,
        out=Path(args.out),
    )


if __name__ == "__main__":
    main()

"""Wczytywanie danych i podzial zbioru po czasie (wspolne dla train/eval/app)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
MOVIES_CSV = DATA_DIR / "movies.csv"
RATINGS_CSV = DATA_DIR / "ratings.csv"

#: od tej oceny film uznajemy za trafiony (relewantny) w metrykach
RELEVANT_FROM = 4.0


def load_movies(path: str | Path | None = None) -> pd.DataFrame:
    """Katalog filmow: movieId, title, year, genres, overview."""
    df = pd.read_csv(path or MOVIES_CSV)
    df["movieId"] = df["movieId"].astype(int)
    df["genres"] = df["genres"].fillna("")
    df["overview"] = df["overview"].fillna("")
    return df.reset_index(drop=True)


def load_ratings(path: str | Path | None = None) -> pd.DataFrame:
    """Oceny: userId, movieId, rating, timestamp (sekundy uniksowe)."""
    df = pd.read_csv(path or RATINGS_CSV)
    df["userId"] = df["userId"].astype(int)
    df["movieId"] = df["movieId"].astype(int)
    df["rating"] = df["rating"].astype(float)
    df["timestamp"] = df["timestamp"].astype("int64")
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


def time_split(ratings: pd.DataFrame, train_frac: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Podzial po czasie: najstarsze ``train_frac`` ocen do treningu, reszta do testu.

    Podzial globalny (jeden punkt odciecia dla wszystkich uzytkownikow) odpowiada
    realnemu scenariuszowi: model zna tylko przeszlosc i przewiduje przyszlosc.
    """
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac musi byc w (0, 1)")
    ordered = ratings.sort_values("timestamp", kind="stable").reset_index(drop=True)
    cut = int(len(ordered) * train_frac)
    if cut <= 0 or cut >= len(ordered):
        raise ValueError("zbyt maly zbior danych do podzialu")
    # nie rozcinamy tej samej sekundy pomiedzy train i test
    boundary = int(ordered.loc[cut - 1, "timestamp"])
    train = ordered[ordered["timestamp"] <= boundary].reset_index(drop=True)
    test = ordered[ordered["timestamp"] > boundary].reset_index(drop=True)
    return train, test


def split_info(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, object]:
    """Opis podzialu do raportu i panelu metryk."""
    def when(frame: pd.DataFrame, col: str = "timestamp") -> str:
        return pd.to_datetime(frame[col], unit="s", utc=True).dt.date.astype(str).iloc[0]

    shared = sorted(set(test["userId"]) & set(train["userId"]))
    return {
        "train_ratings": int(len(train)),
        "test_ratings": int(len(test)),
        "train_users": int(train["userId"].nunique()),
        "test_users": int(test["userId"].nunique()),
        "evaluable_users": len(shared),
        "train_from": when(train.sort_values("timestamp")),
        "train_to": when(train.sort_values("timestamp", ascending=False)),
        "test_from": when(test.sort_values("timestamp")),
        "test_to": when(test.sort_values("timestamp", ascending=False)),
    }

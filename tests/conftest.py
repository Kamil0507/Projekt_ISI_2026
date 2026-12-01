"""Wspolne fixture dla testow."""
from __future__ import annotations

import pandas as pd
import pytest

import data_io


@pytest.fixture(scope="session")
def movies() -> pd.DataFrame:
    return data_io.load_movies()


@pytest.fixture(scope="session")
def ratings() -> pd.DataFrame:
    return data_io.load_ratings()


@pytest.fixture(scope="session")
def split(ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return data_io.time_split(ratings)


@pytest.fixture(scope="session")
def tiny_movies() -> pd.DataFrame:
    """Maly, przewidywalny katalog - latwiej sprawdzic zachowanie silnikow."""
    return pd.DataFrame(
        [
            {"movieId": 1, "title": "Kosmos A", "year": 2001, "genres": "Sci-Fi|Akcja",
             "overview": "statek kosmiczny leci miedzy gwiazdami i walczy z obca flota"},
            {"movieId": 2, "title": "Kosmos B", "year": 2005, "genres": "Sci-Fi|Akcja",
             "overview": "zaloga statku kosmicznego broni stacji przed obca flota"},
            {"movieId": 3, "title": "Romans A", "year": 2010, "genres": "Romans|Dramat",
             "overview": "dwoje ludzi zakochuje sie w malym miasteczku nad morzem"},
            {"movieId": 4, "title": "Romans B", "year": 2012, "genres": "Romans|Dramat",
             "overview": "milosc dwojga ludzi w nadmorskim miasteczku po latach rozlaki"},
        ]
    )


@pytest.fixture(scope="session")
def tiny_ratings() -> pd.DataFrame:
    """Dwie grupy gustow: uzytkownicy 1-2 lubia sci-fi, 3-4 romanse."""
    rows = [
        (1, 1, 5.0, 100), (1, 2, 4.5, 200), (1, 3, 2.0, 300),
        (2, 1, 4.5, 110), (2, 2, 5.0, 210), (2, 4, 1.5, 310),
        (3, 3, 5.0, 120), (3, 4, 4.5, 220), (3, 1, 2.0, 320),
        (4, 3, 4.5, 130), (4, 4, 5.0, 230), (4, 2, 1.5, 330),
    ]
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])

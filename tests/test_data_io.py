"""Testy wczytywania danych i podzialu po czasie."""
from __future__ import annotations

import pandas as pd
import pytest

import data_io


def test_katalog_filmow_ma_wymagane_kolumny(movies: pd.DataFrame):
    assert {"movieId", "title", "year", "genres", "overview"} <= set(movies.columns)
    assert len(movies) > 0
    assert movies["movieId"].is_unique
    assert not movies["overview"].eq("").any()


def test_oceny_sa_w_skali_od_1_do_5(ratings: pd.DataFrame):
    assert ratings["rating"].between(1.0, 5.0).all()
    assert ratings["timestamp"].is_monotonic_increasing


def test_kazda_ocena_wskazuje_istniejacy_film(movies: pd.DataFrame, ratings: pd.DataFrame):
    assert set(ratings["movieId"]) <= set(movies["movieId"])


def test_podzial_po_czasie_nie_miesza_przeszlosci_z_przyszloscia(split):
    train, test = split
    assert len(train) > len(test) > 0
    assert train["timestamp"].max() < test["timestamp"].min()


def test_podzial_zachowuje_wszystkie_oceny(ratings: pd.DataFrame, split):
    train, test = split
    assert len(train) + len(test) == len(ratings)


def test_podzial_trzyma_sie_zadanej_proporcji(ratings: pd.DataFrame):
    train, test = data_io.time_split(ratings, train_frac=0.5)
    assert abs(len(train) / len(ratings) - 0.5) < 0.02


def test_bledna_proporcja_konczy_sie_wyjatkiem(ratings: pd.DataFrame):
    with pytest.raises(ValueError):
        data_io.time_split(ratings, train_frac=1.5)


def test_split_info_opisuje_oba_zbiory(split):
    info = data_io.split_info(*split)
    assert info["train_ratings"] > 0 and info["test_ratings"] > 0
    assert info["evaluable_users"] > 0
    assert info["train_from"] <= info["train_to"] <= info["test_to"]

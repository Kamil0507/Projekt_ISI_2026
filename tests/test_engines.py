"""Testy silnikow: content-based, collaborative filtering, popularnosc."""
from __future__ import annotations

import numpy as np
import pandas as pd

from collaborative import UserBasedCF
from popularity import PopularityRecommender
from recommender import ContentRecommender, build_text, genre_token


# ----------------------------------------------------------------- content-based
def test_genre_token_robi_jeden_token_z_nazwy_gatunku():
    assert genre_token("Sci-Fi") == "g_scifi"
    assert genre_token(" Dramat ") == "g_dramat"


def test_build_text_powtarza_gatunki_zeby_mialy_wieksza_wage():
    row = pd.Series({"overview": "opis filmu", "genres": "Akcja|Dramat"})
    text = build_text(row, genre_weight=3)
    assert text.count("g_akcja") == 3
    assert text.count("g_dramat") == 3


def test_content_znajduje_film_o_podobnym_opisie(tiny_movies: pd.DataFrame):
    engine = ContentRecommender().fit(tiny_movies)
    podobny, _ = engine.similar_movies(1, 1)[0]
    assert podobny == 2                       # Kosmos A -> Kosmos B, nie romans


def test_content_buduje_profil_z_ocen(tiny_movies: pd.DataFrame, tiny_ratings: pd.DataFrame):
    engine = ContentRecommender().fit(tiny_movies, tiny_ratings)
    assert engine.has_user(1)
    scores = engine.scores(1)                 # uzytkownik 1 lubi sci-fi
    assert len(scores) == len(tiny_movies)
    assert scores[0] > scores[2] and scores[1] > scores[2]


def test_content_dziala_bez_historii_na_samych_wyborach(tiny_movies: pd.DataFrame):
    engine = ContentRecommender().fit(tiny_movies)
    profile = engine.profile_from_items([3])  # lubi romans
    scores = engine.scores_from_profile(profile)
    assert scores[3] > scores[0]              # Romans B wyzej niz Kosmos A


def test_content_dla_nieznanego_uzytkownika_zwraca_zera(tiny_movies: pd.DataFrame):
    engine = ContentRecommender().fit(tiny_movies)
    assert not engine.scores(999).any()


# --------------------------------------------------------- collaborative filtering
def test_cf_poleca_to_co_lubia_podobni_uzytkownicy(tiny_movies: pd.DataFrame, tiny_ratings: pd.DataFrame):
    cf = UserBasedCF(k=3).fit(tiny_ratings, tiny_movies["movieId"].to_numpy())
    scores = cf.scores(1)
    index = {int(m): i for i, m in enumerate(cf.movie_ids)}
    assert scores[index[4]] < max(scores)      # romans nie wygrywa u fana sci-fi


def test_cf_znajduje_sasiadow_o_podobnym_guscie(tiny_movies: pd.DataFrame, tiny_ratings: pd.DataFrame):
    cf = UserBasedCF(k=3, min_overlap=1, shrinkage=0.0).fit(tiny_ratings, tiny_movies["movieId"].to_numpy())
    najblizszy = cf.neighbours(1, 1)
    assert najblizszy and najblizszy[0][0] == 2


def test_cf_obsluguje_nowego_uzytkownika(tiny_movies: pd.DataFrame, tiny_ratings: pd.DataFrame):
    cf = UserBasedCF(k=3, min_overlap=1, shrinkage=0.0).fit(tiny_ratings, tiny_movies["movieId"].to_numpy())
    scores = cf.scores_from_ratings({1: 5.0})
    assert scores.shape == (len(tiny_movies),)
    assert np.any(scores > 0)


def test_cf_bez_historii_uzytkownika_nie_wybucha(tiny_movies: pd.DataFrame, tiny_ratings: pd.DataFrame):
    cf = UserBasedCF().fit(tiny_ratings, tiny_movies["movieId"].to_numpy())
    assert not cf.has_user(42)
    assert not cf.scores(42).any()
    assert not cf.seen(42).any()


def test_centrowanie_zmienia_przewidywania(tiny_movies: pd.DataFrame, tiny_ratings: pd.DataFrame):
    ids = tiny_movies["movieId"].to_numpy()
    wycentrowany = UserBasedCF(k=3).fit(tiny_ratings, ids).scores(1)
    surowy = UserBasedCF(k=3, center=False).fit(tiny_ratings, ids).scores(1)
    assert not np.allclose(wycentrowany, surowy)


def test_seen_zaznacza_ocenione_filmy(tiny_movies: pd.DataFrame, tiny_ratings: pd.DataFrame):
    cf = UserBasedCF().fit(tiny_ratings, tiny_movies["movieId"].to_numpy())
    seen = cf.seen(1)
    index = {int(m): i for i, m in enumerate(cf.movie_ids)}
    assert seen[index[1]] and seen[index[3]]
    assert not seen[index[4]]


# -------------------------------------------------------------------- popularnosc
def test_popularnosc_premiuje_filmy_z_wieksza_liczba_ocen(tiny_movies: pd.DataFrame):
    ratings = pd.DataFrame(
        [(u, 1, 5.0, u) for u in range(1, 21)] + [(99, 2, 5.0, 99)],
        columns=["userId", "movieId", "rating", "timestamp"],
    )
    pop = PopularityRecommender().fit(ratings, tiny_movies["movieId"].to_numpy())
    top = pop.top(2)
    assert top[0][0] == 1                      # 20 piatek bije jedna piatke


def test_popularnosc_jest_taka_sama_dla_kazdego(tiny_movies: pd.DataFrame, tiny_ratings: pd.DataFrame):
    pop = PopularityRecommender().fit(tiny_ratings, tiny_movies["movieId"].to_numpy())
    assert np.allclose(pop.scores(1), pop.scores(3))

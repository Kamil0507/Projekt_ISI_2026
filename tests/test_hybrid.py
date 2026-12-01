"""Testy hybrydy: wagi, przelaczniki ablacji, cold start."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import hybrid
from hybrid import ABLATIONS, minmax


def test_minmax_skaluje_do_zera_i_jedynki():
    out = minmax(np.array([1.0, 3.0, 5.0]), ignore_zeros=False)
    assert out.min() == 0.0 and out.max() == 1.0


def test_minmax_zostawia_zera_jako_brak_przewidywania():
    out = minmax(np.array([0.0, 2.0, 4.0]), ignore_zeros=True)
    assert out[0] == 0.0 and out[2] == 1.0


def test_wagi_sumuja_sie_do_jedynki(tiny_movies, tiny_ratings):
    model = hybrid.build(tiny_movies, tiny_ratings, weight=0.3)
    assert sum(model.active_weights().values()) == pytest.approx(1.0)


def test_wylaczony_silnik_znika_z_wag(tiny_movies, tiny_ratings):
    model = hybrid.build(tiny_movies, tiny_ratings, weight=0.3)
    model.use_cf = False
    weights = model.active_weights()
    assert "cf" not in weights
    assert sum(weights.values()) == pytest.approx(1.0)


def test_jedyny_silnik_osobisty_bierze_calosc_wagi(tiny_movies, tiny_ratings):
    model = hybrid.build(tiny_movies, tiny_ratings, weight=0.8)
    model.use_cf = False
    model.use_popularity = False
    assert model.active_weights() == {"content": 1.0}


def test_waga_przesuwa_wynik_miedzy_silnikami(tiny_movies, tiny_ratings):
    model = hybrid.build(tiny_movies, tiny_ratings, weight=0.0)
    tylko_content = model.scores(user_id=1)
    model.weight = 1.0
    tylko_cf = model.scores(user_id=1)
    assert not np.allclose(tylko_content, tylko_cf)


def test_rekomendacje_pomijaja_obejrzane(tiny_movies, tiny_ratings):
    model = hybrid.build(tiny_movies, tiny_ratings)
    polecone = model.recommend_ids(1, n=4)
    ocenione = set(tiny_ratings[tiny_ratings["userId"] == 1]["movieId"])
    assert not set(polecone) & ocenione


def test_exclude_usuwa_wskazane_filmy(tiny_movies, tiny_ratings):
    model = hybrid.build(tiny_movies, tiny_ratings)
    polecone = model.recommend(user_id=1, n=4, exclude=[4], exclude_seen=False)
    assert 4 not in [item["movieId"] for item in polecone]


def test_cold_start_poleca_po_gatunku_wybranych_filmow(tiny_movies, tiny_ratings):
    model = hybrid.build(tiny_movies, tiny_ratings)
    polecone = model.recommend(liked=[3], n=1, exclude_seen=False)
    assert polecone[0]["movieId"] == 4          # po romansie kolejny romans


def test_cold_start_nie_poleca_juz_wybranych(tiny_movies, tiny_ratings):
    model = hybrid.build(tiny_movies, tiny_ratings)
    polecone = [item["movieId"] for item in model.recommend(liked=[1, 2], n=4, exclude_seen=False)]
    assert 1 not in polecone and 2 not in polecone


def test_karta_rekomendacji_ma_komplet_pol(tiny_movies, tiny_ratings):
    model = hybrid.build(tiny_movies, tiny_ratings)
    item = model.recommend(user_id=1, n=1, explain=True)[0]
    assert {"rank", "movieId", "title", "genres", "score", "parts", "why"} <= set(item)
    assert set(item["parts"]) == set(model.active_weights())
    assert item["why"]


def test_wszystkie_warianty_ablacji_dzialaja(tiny_movies, tiny_ratings):
    for nazwa, spec in ABLATIONS.items():
        params = dict(spec["params"])
        center = params.pop("center_ratings", True)
        model = hybrid.build(tiny_movies, tiny_ratings, center_ratings=center, **params)
        assert model.recommend_ids(1, n=2), f"wariant {nazwa} nie zwrocil rekomendacji"


def test_sama_popularnosc_daje_ten_sam_ranking_wszystkim(tiny_movies, tiny_ratings):
    model = hybrid.build(tiny_movies, tiny_ratings, use_content=False, use_cf=False)
    a = model.recommend(user_id=1, n=4, exclude_seen=False)
    b = model.recommend(user_id=3, n=4, exclude_seen=False)
    assert [i["movieId"] for i in a] == [i["movieId"] for i in b]


def test_hybryda_na_prawdziwych_danych_zwraca_piec_pozycji(movies: pd.DataFrame, split):
    train, _ = split
    model = hybrid.build(movies, train, weight=0.2, k=20)
    items = model.recommend(user_id=int(train["userId"].iloc[0]), n=5, explain=True)
    assert len(items) == 5
    assert items[0]["score"] >= items[-1]["score"]

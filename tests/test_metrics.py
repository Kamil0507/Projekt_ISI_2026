"""Testy metryk: precision@k, recall@k, nDCG@k."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from metrics import evaluate_users, ndcg_at_k, precision_at_k, recall_at_k, relevant_items


def test_precision_liczy_trafienia_w_top_k():
    assert precision_at_k([1, 2, 3, 4, 5], {2, 5, 9}, k=5) == 0.4
    assert precision_at_k([1, 2, 3], {1, 2, 3}, k=3) == 1.0
    assert precision_at_k([7, 8], {1}, k=5) == 0.0


def test_precision_ignoruje_pozycje_ponizej_k():
    # trafienie na pozycji 6 nie liczy sie przy k = 5
    assert precision_at_k([9, 9, 9, 9, 9, 1], {1}, k=5) == 0.0


def test_recall_odnosi_sie_do_liczby_trafionych_filmow():
    assert recall_at_k([1, 2, 3, 4, 5], {2, 5, 9, 11}, k=5) == 0.5
    assert recall_at_k([1], set(), k=5) == 0.0


def test_ndcg_nagradza_trafienia_wyzej_w_rankingu():
    wysoko = ndcg_at_k([1, 9, 9, 9, 9], {1}, k=5)
    nisko = ndcg_at_k([9, 9, 9, 9, 1], {1}, k=5)
    assert wysoko == 1.0
    assert 0 < nisko < wysoko


def test_ndcg_zgodny_z_recznym_rachunkiem():
    # trafienia na pozycjach 2 i 3, dwa filmy relewantne
    dcg = 1 / math.log2(3) + 1 / math.log2(4)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k([9, 1, 2], {1, 2}, k=3) == pytest.approx(dcg / idcg)


def test_relevant_items_bierze_tylko_wysokie_oceny():
    test = pd.DataFrame(
        {"userId": [1, 1, 2], "movieId": [10, 11, 12], "rating": [4.5, 3.0, 5.0], "timestamp": [1, 2, 3]}
    )
    assert relevant_items(test) == {1: {10}, 2: {12}}


def test_evaluate_users_usrednia_po_uzytkownikach():
    test = pd.DataFrame(
        {
            "userId": [1, 1, 2, 2],
            "movieId": [10, 11, 20, 21],
            "rating": [5.0, 5.0, 5.0, 2.0],
            "timestamp": [1, 2, 3, 4],
        }
    )
    # uzytkownik 1: 1 trafienie na 5, uzytkownik 2: 1 trafienie na 5
    scores = evaluate_users(lambda user: [10, 20, 99, 98, 97], test, k=5, catalog_size=100)
    assert scores["users"] == 2
    assert scores["precision@5"] == 0.2
    assert scores["recall@5"] == 0.75        # user 1: 1/2, user 2: 1/1

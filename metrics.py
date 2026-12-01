"""Metryki jakosci rekomendacji: precision@k, recall@k, nDCG@k.

Relewancja jest binarna: film jest trafiony, jesli uzytkownik ocenil go w
czesci testowej na co najmniej ``RELEVANT_FROM`` (domyslnie 4.0). Metryki
liczymy per uzytkownik i usredniamy (makro-srednia), bo inaczej kilku bardzo
aktywnych widzow zdominowaloby wynik.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence

import pandas as pd

from data_io import RELEVANT_FROM


def precision_at_k(recommended: Sequence[int], relevant: Iterable[int], k: int = 5) -> float:
    """Jaka czesc z k polecanych filmow uzytkownik faktycznie polubil."""
    if k <= 0:
        return 0.0
    top = list(recommended)[:k]
    relevant = set(relevant)
    return sum(1 for movie in top if movie in relevant) / k


def recall_at_k(recommended: Sequence[int], relevant: Iterable[int], k: int = 5) -> float:
    """Jaka czesc filmow, ktore uzytkownik polubil, znalazla sie w k polecanych."""
    relevant = set(relevant)
    if not relevant:
        return 0.0
    top = list(recommended)[:k]
    return sum(1 for movie in top if movie in relevant) / len(relevant)


def ndcg_at_k(recommended: Sequence[int], relevant: Iterable[int], k: int = 5) -> float:
    """nDCG dla relewancji binarnej - nagradza trafienia wysoko w rankingu."""
    relevant = set(relevant)
    if not relevant:
        return 0.0
    top = list(recommended)[:k]
    dcg = sum(1.0 / math.log2(i + 2) for i, movie in enumerate(top) if movie in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


def relevant_items(test: pd.DataFrame, relevant_from: float = RELEVANT_FROM) -> dict[int, set[int]]:
    """Mapa uzytkownik -> zbior trafionych filmow w czesci testowej."""
    hits = test[test["rating"] >= relevant_from]
    return {int(user): set(group["movieId"].astype(int)) for user, group in hits.groupby("userId")}


def evaluate_users(
    recommend: Callable[[int], Sequence[int]],
    test: pd.DataFrame,
    users: Iterable[int] | None = None,
    k: int = 5,
    relevant_from: float = RELEVANT_FROM,
    catalog_size: int | None = None,
) -> dict[str, float]:
    """Usrednia metryki po uzytkownikach, ktorzy maja w tescie co najmniej jedno trafienie.

    ``recommend`` dostaje identyfikator uzytkownika i zwraca liste polecanych
    filmow (najlepszy pierwszy).
    """
    truth = relevant_items(test, relevant_from)
    candidates = list(users) if users is not None else list(truth)

    precision: list[float] = []
    recall: list[float] = []
    ndcg: list[float] = []
    covered: set[int] = set()

    for user in candidates:
        relevant = truth.get(int(user))
        if not relevant:
            continue
        recommended = list(recommend(int(user)))[:k]
        covered.update(recommended)
        precision.append(precision_at_k(recommended, relevant, k))
        recall.append(recall_at_k(recommended, relevant, k))
        ndcg.append(ndcg_at_k(recommended, relevant, k))

    count = len(precision)
    mean = lambda values: round(sum(values) / count, 4) if count else 0.0  # noqa: E731
    return {
        f"precision@{k}": mean(precision),
        f"recall@{k}": mean(recall),
        f"ndcg@{k}": mean(ndcg),
        "users": count,
        "catalog_coverage": round(
            len(covered) / max(catalog_size or len(set(test["movieId"])), 1), 4
        ),
    }

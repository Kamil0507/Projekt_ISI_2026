"""Baseline popularnosciowy - punkt odniesienia dla hybrydy.

Kazdemu uzytkownikowi proponuje to samo: filmy z najwyzsza srednia ocena
tlumiona liczba glosow (srednia bayesowska), wiec tytul z pieciu piatek nie
wyprzedza filmu, ktory ma 4.6 ze dwustu ocen.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class PopularityRecommender:
    """Nieosobisty baseline: srednia bayesowska ocen filmu."""

    damping: float = 20.0       # ile "sztucznych" ocen w sredniej globalnej

    movie_ids: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    scores_vector: np.ndarray = field(default_factory=lambda: np.zeros(0))
    counts: np.ndarray = field(default_factory=lambda: np.zeros(0))
    means: np.ndarray = field(default_factory=lambda: np.zeros(0))
    global_mean: float = 0.0

    name = "popularity"

    def fit(self, ratings: pd.DataFrame, movie_ids: np.ndarray | None = None) -> "PopularityRecommender":
        if movie_ids is None:
            movie_ids = np.sort(ratings["movieId"].unique())
        self.movie_ids = np.asarray(movie_ids, dtype=int)
        index = {int(m): i for i, m in enumerate(self.movie_ids)}

        self.counts = np.zeros(len(self.movie_ids))
        self.means = np.zeros(len(self.movie_ids))
        known = ratings[ratings["movieId"].isin(index)]
        self.global_mean = float(known["rating"].mean()) if len(known) else 0.0

        grouped = known.groupby("movieId")["rating"].agg(["count", "mean"])
        for movie, row in grouped.iterrows():
            i = index[int(movie)]
            self.counts[i] = float(row["count"])
            self.means[i] = float(row["mean"])

        self.scores_vector = (
            self.counts * self.means + self.damping * self.global_mean
        ) / (self.counts + self.damping)
        self.scores_vector[self.counts == 0] = 0.0
        return self

    def scores(self, user_id: int | None = None) -> np.ndarray:
        """Ten sam ranking dla kazdego - baseline jest nieosobisty."""
        return self.scores_vector.copy()

    def top(self, n: int = 10) -> list[tuple[int, float]]:
        order = np.argsort(-self.scores_vector)[:n]
        return [(int(self.movie_ids[i]), float(self.scores_vector[i])) for i in order]

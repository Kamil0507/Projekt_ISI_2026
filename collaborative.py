"""Collaborative filtering user-based (lab 3).

Pomysl: szukamy uzytkownikow o podobnym guscie (podobienstwo kosinusowe na
wektorach ocen) i przewidujemy ocene filmu jako srednia ocen k najblizszych
sasiadow, wazona podobienstwem.

Parametr ``center`` wlacza centrowanie ocen wzgledem sredniej uzytkownika.
Bez centrowania uzytkownik oceniajacy wszystko na 5 wyglada na podobnego do
kazdego - to jedna z pozycji w tabeli ablacji.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class UserBasedCF:
    """Rekomendacje na podstawie ocen innych uzytkownikow."""

    k: int = 20                 # liczba sasiadow
    center: bool = True         # centrowanie ocen wzgledem sredniej uzytkownika
    min_overlap: int = 2        # minimalna liczba wspolnie ocenionych filmow
    shrinkage: float = 10.0     # tlumi podobienstwa oparte na malym przecieciu
    support_shrinkage: float = 3.0  # tlumi przewidywania oparte na 1-2 sasiadach

    movie_ids: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    user_ids: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))   # oceny (0 = brak)
    mask: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    user_means: np.ndarray = field(default_factory=lambda: np.zeros(0))
    global_mean: float = 0.0
    _user_index: dict[int, int] = field(default_factory=dict)
    _index: dict[int, int] = field(default_factory=dict)

    name = "cf"

    # ------------------------------------------------------------------ trening
    def fit(self, ratings: pd.DataFrame, movie_ids: np.ndarray | None = None) -> "UserBasedCF":
        if movie_ids is None:
            movie_ids = np.sort(ratings["movieId"].unique())
        self.movie_ids = np.asarray(movie_ids, dtype=int)
        self._index = {int(m): i for i, m in enumerate(self.movie_ids)}

        known = ratings[ratings["movieId"].isin(self._index)]
        self.user_ids = np.sort(known["userId"].unique()).astype(int)
        self._user_index = {int(u): i for i, u in enumerate(self.user_ids)}

        self.matrix = np.zeros((len(self.user_ids), len(self.movie_ids)))
        rows = known["userId"].map(self._user_index).to_numpy()
        cols = known["movieId"].map(self._index).to_numpy()
        self.matrix[rows, cols] = known["rating"].to_numpy()
        self.mask = self.matrix > 0

        counts = self.mask.sum(axis=1)
        sums = self.matrix.sum(axis=1)
        self.global_mean = float(known["rating"].mean()) if len(known) else 0.0
        self.user_means = np.where(counts > 0, sums / np.maximum(counts, 1), self.global_mean)
        return self

    # ------------------------------------------------------- podobienstwa
    def _vectors(self) -> np.ndarray:
        """Macierz ocen uzyta do liczenia podobienstw (opcjonalnie wycentrowana)."""
        if not self.center:
            return self.matrix
        centered = self.matrix - self.user_means[:, None]
        return np.where(self.mask, centered, 0.0)

    def _similarities(self, vector: np.ndarray, mask: np.ndarray, skip: int | None = None) -> np.ndarray:
        """Podobienstwo kosinusowe wektora do wszystkich uzytkownikow (z tlumieniem)."""
        others = self._vectors()
        num = others @ vector
        denom = np.linalg.norm(others, axis=1) * np.linalg.norm(vector)
        sims = np.divide(num, denom, out=np.zeros_like(num), where=denom > 0)

        overlap = self.mask @ mask.astype(float)
        damped = overlap + self.shrinkage
        factor = np.divide(overlap, damped, out=np.zeros_like(overlap), where=damped > 0)
        sims = sims * factor                                     # shrinkage wg przeciecia
        sims[overlap < self.min_overlap] = 0.0
        if skip is not None:
            sims[skip] = 0.0
        return sims

    def _predict(self, sims: np.ndarray, base: float) -> np.ndarray:
        """Przewidywane oceny wszystkich filmow na podstawie k najlepszych sasiadow.

        Mianownik powiekszamy o ``support_shrinkage``: film oceniony przez
        jednego entuzjastycznego sasiada jest sciagany w strone sredniej
        uzytkownika, a nie wyrzucany na szczyt rankingu. Bez tej regularyzacji
        precision@5 CF spada z ~0.37 do ~0.23 (szum malych probek).
        """
        positive = np.where(sims > 0)[0]
        if positive.size == 0:
            return np.zeros(len(self.movie_ids))
        top = positive[np.argsort(-sims[positive])[: max(self.k, 1)]]

        weights = sims[top]
        contrib = self._vectors()[top]                     # wycentrowane lub surowe oceny
        rated = self.mask[top]

        num = weights @ np.where(rated, contrib, 0.0)
        den = np.abs(weights) @ rated.astype(float)
        damped = den + self.support_shrinkage
        out = np.divide(num, damped, out=np.zeros_like(num), where=damped > 0)
        if self.center:
            out = np.where(den > 0, out + base, 0.0)
        return out

    # ------------------------------------------------------------------- uzycie
    def has_user(self, user_id: int) -> bool:
        return int(user_id) in self._user_index

    def scores(self, user_id: int) -> np.ndarray:
        if not self.has_user(user_id):
            return np.zeros(len(self.movie_ids))
        idx = self._user_index[int(user_id)]
        sims = self._similarities(self._vectors()[idx], self.mask[idx], skip=idx)
        return self._predict(sims, float(self.user_means[idx]))

    def scores_from_ratings(self, ratings: dict[int, float]) -> np.ndarray:
        """Przewidywania dla uzytkownika, ktorego nie bylo w treningu (cold start)."""
        vector = np.zeros(len(self.movie_ids))
        mask = np.zeros(len(self.movie_ids), dtype=bool)
        for movie, rating in ratings.items():
            if int(movie) in self._index:
                vector[self._index[int(movie)]] = float(rating)
                mask[self._index[int(movie)]] = True
        if not mask.any():
            return np.zeros(len(self.movie_ids))

        mean = float(vector[mask].mean())
        probe = np.where(mask, vector - mean, 0.0) if self.center else vector
        if self.center and not np.any(np.abs(probe) > 1e-9):
            # cold start: wszystkie wskazane filmy maja te sama ocene (np. same "lubie"),
            # wiec wlasna srednia zerowalaby wektor - centrujemy srednia globalna
            probe = np.where(mask, vector - self.global_mean, 0.0)
        sims = self._similarities(probe, mask)
        return self._predict(sims, mean)

    def seen(self, user_id: int) -> np.ndarray:
        """Filmy, ktore uzytkownik juz ocenil (do wykluczenia z rekomendacji)."""
        if not self.has_user(user_id):
            return np.zeros(len(self.movie_ids), dtype=bool)
        return self.mask[self._user_index[int(user_id)]].copy()

    def neighbours(self, user_id: int, n: int = 5) -> list[tuple[int, float]]:
        """Najblizsi sasiedzi - do wyjasnien w UI."""
        if not self.has_user(user_id):
            return []
        idx = self._user_index[int(user_id)]
        sims = self._similarities(self._vectors()[idx], self.mask[idx], skip=idx)
        order = np.argsort(-sims)[:n]
        return [(int(self.user_ids[i]), float(sims[i])) for i in order if sims[i] > 0]

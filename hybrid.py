"""Hybryda content-based + collaborative filtering + popularnosc.

Kazdy silnik zwraca wektor ocen dla wszystkich filmow. Skale sa nieporownywalne
(podobienstwo kosinusowe 0-1 kontra przewidywana ocena 1-5), wiec przed
zmieszaniem normalizujemy kazdy wektor do przedzialu [0, 1] (min-max) i dopiero
wtedy liczymy wazona sume.

Przelaczniki ``use_*`` sluza ablacji - wylaczenie skladnika pokazuje, ile
jakosci wnosil. Lista wariantow do tabeli ablacji: ``ABLATIONS``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from collaborative import UserBasedCF
from popularity import PopularityRecommender
from recommender import ContentRecommender

#: warianty do tabeli ablacji (nazwa -> opis + nadpisane ustawienia hybrydy)
ABLATIONS: dict[str, dict[str, object]] = {
    "full": {"label": "Pelna hybryda", "params": {}},
    "no_cf": {"label": "Bez CF (content + popularnosc)", "params": {"use_cf": False}},
    "no_content": {"label": "Bez content (CF + popularnosc)", "params": {"use_content": False}},
    "no_popularity": {"label": "Bez popularnosci", "params": {"use_popularity": False}},
    "no_centering": {"label": "Bez centrowania ocen w CF", "params": {"center_ratings": False}},
    "only_content": {"label": "Sam content-based", "params": {"use_cf": False, "use_popularity": False}},
    "only_cf": {"label": "Sam collaborative filtering", "params": {"use_content": False, "use_popularity": False}},
    "only_popularity": {"label": "Sama popularnosc (baseline)", "params": {"use_content": False, "use_cf": False}},
}


def minmax(vector: np.ndarray, ignore_zeros: bool = True) -> np.ndarray:
    """Skalowanie do [0, 1].

    ``ignore_zeros=True`` (CF, popularnosc): zero znaczy "brak przewidywania",
    taki film zostaje na dnie rankingu i nie wplywa na skale.
    ``ignore_zeros=False`` (content): skalujemy caly zakres, bo ujemne
    podobienstwo to pelnoprawna informacja "nie pasuje do profilu".
    """
    vector = np.asarray(vector, dtype=float)
    valid = vector != 0 if ignore_zeros else np.ones_like(vector, dtype=bool)
    out = np.zeros_like(vector)
    if not valid.any():
        return out
    lo, hi = float(vector[valid].min()), float(vector[valid].max())
    if hi - lo < 1e-12:
        out[valid] = 1.0
        return out
    out[valid] = (vector[valid] - lo) / (hi - lo)
    return out


@dataclass
class HybridRecommender:
    """Laczy trzy silniki, obsluguje ablacje i cold start."""

    content: ContentRecommender
    cf: UserBasedCF
    popularity: PopularityRecommender
    movies: pd.DataFrame

    weight: float = 0.5                 # waga CF w mieszance content/CF (0 = sam content)
    popularity_weight: float = 0.10     # ile dokladamy z baseline popularnosciowego
    use_content: bool = True
    use_cf: bool = True
    use_popularity: bool = True

    _titles: dict[int, str] = field(default_factory=dict, repr=False)
    _genres: dict[int, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.movie_ids = np.asarray(self.content.movie_ids, dtype=int)
        self._index = {int(m): i for i, m in enumerate(self.movie_ids)}
        self._titles = dict(zip(self.movies["movieId"].astype(int), self.movies["title"]))
        self._genres = dict(zip(self.movies["movieId"].astype(int), self.movies["genres"]))

    # ------------------------------------------------------------------- wagi
    def active_weights(self) -> dict[str, float]:
        """Wagi po uwzglednieniu wylaczonych silnikow (sumuja sie do 1)."""
        personal: dict[str, float] = {}
        if self.use_content:
            personal["content"] = 1.0 - self.weight
        if self.use_cf:
            personal["cf"] = self.weight
        if len(personal) == 1:                      # jeden silnik osobisty bierze calosc
            personal = {next(iter(personal)): 1.0}

        weights = dict(personal)
        if self.use_popularity:
            weights["popularity"] = self.popularity_weight if personal else 1.0
        total = sum(weights.values())
        if total <= 0:
            return {}
        return {name: value / total for name, value in weights.items()}

    # ----------------------------------------------------------------- oceny
    def components(
        self,
        user_id: int | None = None,
        liked: list[int] | None = None,
        probe_ratings: dict[int, float] | None = None,
    ) -> dict[str, np.ndarray]:
        """Znormalizowane oceny poszczegolnych silnikow."""
        out: dict[str, np.ndarray] = {}
        if self.use_content:
            if liked is not None:
                profile = self.content.profile_from_items(list(liked))
                raw = self.content.scores_from_profile(profile)
            else:
                raw = self.content.scores(int(user_id))
            out["content"] = minmax(raw, ignore_zeros=False)
        if self.use_cf:
            if probe_ratings is not None:
                raw = self.cf.scores_from_ratings(probe_ratings)
            elif liked is not None:
                raw = self.cf.scores_from_ratings({int(m): 5.0 for m in liked})
            else:
                raw = self.cf.scores(int(user_id))
            out["cf"] = minmax(raw)
        if self.use_popularity:
            out["popularity"] = minmax(self.popularity.scores())
        return out

    def scores(self, user_id: int | None = None, liked: list[int] | None = None) -> np.ndarray:
        """Zmieszany wynik hybrydy dla wszystkich filmow."""
        parts = self.components(user_id=user_id, liked=liked)
        total = np.zeros(len(self.movie_ids))
        for name, weight in self.active_weights().items():
            total += weight * parts[name]
        return total

    # ------------------------------------------------------------ rekomendacje
    def recommend(
        self,
        user_id: int | None = None,
        n: int = 5,
        liked: list[int] | None = None,
        exclude: list[int] | None = None,
        exclude_seen: bool = True,
        explain: bool = False,
    ) -> list[dict[str, object]]:
        """Lista ``n`` filmow z najwyzszym wynikiem hybrydy."""
        parts = self.components(user_id=user_id, liked=liked)
        weights = self.active_weights()
        total = np.zeros(len(self.movie_ids))
        for name, weight in weights.items():
            total += weight * parts[name]

        blocked = np.zeros(len(self.movie_ids), dtype=bool)
        if exclude_seen and user_id is not None and self.cf.has_user(user_id):
            blocked |= self.cf.seen(int(user_id))
        for movie in list(exclude or []) + list(liked or []):
            if int(movie) in self._index:
                blocked[self._index[int(movie)]] = True

        candidates = np.where(~blocked)[0]
        if candidates.size == 0:
            return []
        order = candidates[np.argsort(-total[candidates])][:n]

        result: list[dict[str, object]] = []
        for rank, i in enumerate(order, start=1):
            movie_id = int(self.movie_ids[i])
            item: dict[str, object] = {
                "rank": rank,
                "movieId": movie_id,
                "title": self._titles.get(movie_id, str(movie_id)),
                "genres": self._genres.get(movie_id, ""),
                "score": round(float(total[i]), 4),
                "parts": {name: round(float(parts[name][i]), 4) for name in weights},
            }
            if explain:
                item["why"] = self._explain(movie_id, parts, weights, i, user_id)
            result.append(item)
        return result

    def recommend_ids(self, user_id: int, n: int = 5, exclude_seen: bool = True) -> list[int]:
        """Same identyfikatory - wygodne w metrykach."""
        return [int(r["movieId"]) for r in self.recommend(user_id=user_id, n=n, exclude_seen=exclude_seen)]

    def _explain(
        self,
        movie_id: int,
        parts: dict[str, np.ndarray],
        weights: dict[str, float],
        i: int,
        user_id: int | None,
    ) -> str:
        """Krotkie uzasadnienie rekomendacji - pokazywane w UI."""
        if not weights:
            return ""
        best = max(weights, key=lambda name: weights[name] * float(parts[name][i]))
        if best == "content":
            similar = self.content.similar_movies(movie_id, 1)
            if similar:
                return "podobny opis i gatunki jak " + str(self._titles.get(similar[0][0], ""))
            return "opis i gatunki zgodne z Twoim profilem"
        if best == "cf":
            neighbours = self.cf.neighbours(int(user_id), 1) if user_id is not None else []
            if neighbours:
                return f"wysoko oceniony przez widzow o podobnym guscie (np. uzytkownik {neighbours[0][0]})"
            return "wysoko oceniony przez widzow o podobnym guscie"
        return "wysoka srednia ocen wsrod wszystkich widzow"


def build(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    weight: float = 0.5,
    k: int = 20,
    center_ratings: bool = True,
    **flags: object,
) -> HybridRecommender:
    """Buduje hybryde od zera na podanym zbiorze treningowym (eval, testy)."""
    movie_ids = movies["movieId"].to_numpy(dtype=int)
    content = ContentRecommender().fit(movies, ratings)
    cf = UserBasedCF(k=k, center=center_ratings).fit(ratings, movie_ids)
    pop = PopularityRecommender().fit(ratings, movie_ids)
    return HybridRecommender(
        content=content, cf=cf, popularity=pop, movies=movies, weight=weight, **flags
    )

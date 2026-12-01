"""Silnik content-based: TF-IDF na opisach i gatunkach filmow (lab 2).

Pomysl:
  1. kazdy film zamieniamy w wektor TF-IDF z opisu fabuly + gatunkow,
  2. profil uzytkownika to srednia wektorow ocenionych filmow wazona
     ocena wycentrowana wzgledem jego sredniej (lubi -> plus, nie lubi -> minus),
  3. ocena filmu = podobienstwo kosinusowe profilu i wektora filmu.

Dzieki centrowaniu profil uwzglednia takze negatywne preferencje, a nie tylko to,
co uzytkownik w ogole ogladal.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

# Polskie slowa funkcyjne - nic nie wnosza do opisu fabuly.
POLISH_STOPWORDS = [
    "a", "aby", "albo", "ale", "az", "bez", "bo", "by", "byc", "byl", "byla", "byli", "bylo",
    "co", "cos", "czy", "dla", "do", "gdy", "gdzie", "go", "i", "ich", "ja", "jak", "jako",
    "je", "jego", "jej", "jest", "jeszcze", "juz", "kiedy", "kto", "ktora", "ktore", "ktorego",
    "ktorej", "ktory", "ktorym", "ktorzy", "lub", "ma", "maja", "mu", "musi", "na", "nad",
    "nawet", "nia", "nic", "nich", "nie", "nim", "niz", "no", "o", "od", "oraz", "po", "pod",
    "podczas", "ponad", "potem", "przed", "przez", "przy", "sa", "sie", "siebie", "sobie",
    "swoje", "swoja", "swoj", "tak", "takze", "tam", "te", "tego", "tej", "ten", "teraz",
    "to", "tylko", "tym", "u", "w", "we", "wiec", "wszystko", "z", "za", "ze", "zeby",
]

_NON_WORD = re.compile(r"[^0-9a-zA-ZÀ-ſ_\s]+")


def genre_token(genre: str) -> str:
    """'Sci-Fi' -> 'g_scifi' - jeden token, zeby TF-IDF nie rozbijal nazwy gatunku."""
    return "g_" + re.sub(r"[^0-9a-z]", "", genre.strip().lower())


def build_text(row: pd.Series, genre_weight: int = 3) -> str:
    """Tekst filmu dla TF-IDF: opis + gatunki powtorzone ``genre_weight`` razy."""
    overview = _NON_WORD.sub(" ", str(row.get("overview", "")).lower())
    genres = [g for g in str(row.get("genres", "")).split("|") if g]
    tokens = [genre_token(g) for g in genres] * max(genre_weight, 1)
    return " ".join([overview, *tokens]).strip()


@dataclass
class ContentRecommender:
    """Rekomendacje na podstawie tresci (TF-IDF + podobienstwo kosinusowe)."""

    genre_weight: int = 3
    min_df: int = 1
    max_df: float = 0.6

    movie_ids: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    vectorizer: TfidfVectorizer | None = None
    item_vectors: object = None          # sparse, znormalizowane wiersze (L2)
    user_means: dict[int, float] = field(default_factory=dict)
    _user_profiles: object = None        # macierz uzytkownik x cecha
    _user_index: dict[int, int] = field(default_factory=dict)
    _index: dict[int, int] = field(default_factory=dict)

    name = "content"

    # ------------------------------------------------------------------ trening
    def fit(self, movies: pd.DataFrame, ratings: pd.DataFrame | None = None) -> "ContentRecommender":
        movies = movies.reset_index(drop=True)
        self.movie_ids = movies["movieId"].to_numpy(dtype=int)
        self._index = {int(m): i for i, m in enumerate(self.movie_ids)}

        corpus = [build_text(row, self.genre_weight) for _, row in movies.iterrows()]
        self.vectorizer = TfidfVectorizer(
            stop_words=POLISH_STOPWORDS,
            sublinear_tf=True,
            min_df=self.min_df,
            max_df=self.max_df,
        )
        self.item_vectors = normalize(self.vectorizer.fit_transform(corpus))

        if ratings is not None and len(ratings):
            self._fit_profiles(ratings)
        return self

    def _fit_profiles(self, ratings: pd.DataFrame) -> None:
        known = ratings[ratings["movieId"].isin(self._index)]
        self.user_means = known.groupby("userId")["rating"].mean().to_dict()
        users = sorted(self.user_means)
        self._user_index = {u: i for i, u in enumerate(users)}

        profiles = np.zeros((len(users), self.item_vectors.shape[1]))
        items = self.item_vectors.toarray()
        for user, group in known.groupby("userId", sort=False):
            rows = [self._index[int(m)] for m in group["movieId"]]
            weights = group["rating"].to_numpy() - self.user_means[int(user)]
            if not np.any(np.abs(weights) > 1e-9):      # same identyczne oceny
                weights = np.ones_like(weights)
            profiles[self._user_index[int(user)]] = weights @ items[rows]
        self._user_profiles = normalize(profiles)

    # ------------------------------------------------------------------- uzycie
    def has_user(self, user_id: int) -> bool:
        return int(user_id) in self._user_index

    def profile_from_items(self, liked: list[int], disliked: list[int] | None = None) -> np.ndarray:
        """Profil z samej listy filmow - uzywany przy cold starcie nowego uzytkownika."""
        items = self.item_vectors
        vec = np.zeros(items.shape[1])
        for movie in liked:
            if int(movie) in self._index:
                vec += items[self._index[int(movie)]].toarray().ravel()
        for movie in disliked or []:
            if int(movie) in self._index:
                vec -= 0.5 * items[self._index[int(movie)]].toarray().ravel()
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def scores(self, user_id: int) -> np.ndarray:
        """Wektor ocen dla wszystkich filmow (kolejnosc jak ``movie_ids``)."""
        if not self.has_user(user_id):
            return np.zeros(len(self.movie_ids))
        profile = self._user_profiles[self._user_index[int(user_id)]]
        return np.asarray(self.item_vectors @ profile).ravel()

    def scores_from_profile(self, profile: np.ndarray) -> np.ndarray:
        return np.asarray(self.item_vectors @ profile).ravel()

    def similar_movies(self, movie_id: int, n: int = 5) -> list[tuple[int, float]]:
        """Najbardziej podobne tytuly - do wyjasnien 'bo podobny do...' w UI."""
        if int(movie_id) not in self._index:
            return []
        vec = self.item_vectors[self._index[int(movie_id)]]
        sims = np.asarray((self.item_vectors @ vec.T).todense()).ravel()
        sims[self._index[int(movie_id)]] = -np.inf
        order = np.argsort(-sims)[:n]
        return [(int(self.movie_ids[i]), float(sims[i])) for i in order]

    def top_terms(self, movie_id: int, n: int = 6) -> list[str]:
        """Najwazniejsze slowa opisu filmu - uzywane w wyjasnieniach rekomendacji."""
        if int(movie_id) not in self._index or self.vectorizer is None:
            return []
        row = self.item_vectors[self._index[int(movie_id)]].toarray().ravel()
        names = self.vectorizer.get_feature_names_out()
        order = np.argsort(-row)[:n]
        return [str(names[i]) for i in order if row[i] > 0]

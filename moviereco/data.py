"""Loading, synthetic generation and splitting of MovieLens-format data."""
from pathlib import Path

import numpy as np
import pandas as pd

GENRES_MOCK = ["Action", "Comedy", "Drama", "Romance", "Sci-Fi", "Horror", "Animation", "Documentary"]


def load_movielens(data_dir):
    """Load ratings.csv and movies.csv (ml-latest-small / ml-latest layout).

    Also accepts the ml-1m layout (ratings.dat / movies.dat with '::').
    Returns (ratings[userId, movieId, rating, timestamp], movies[movieId, title, genres]).
    """
    d = Path(data_dir)
    if (d / "ratings.csv").exists():
        ratings = pd.read_csv(d / "ratings.csv")
        movies = pd.read_csv(d / "movies.csv")
    elif (d / "ratings.dat").exists():
        ratings = pd.read_csv(d / "ratings.dat", sep="::", engine="python",
                              names=["userId", "movieId", "rating", "timestamp"])
        movies = pd.read_csv(d / "movies.dat", sep="::", engine="python",
                             names=["movieId", "title", "genres"], encoding="latin-1")
    else:
        raise FileNotFoundError(f"No ratings.csv or ratings.dat in {d}")
    missing = {"userId", "movieId", "rating"} - set(ratings.columns)
    if missing:
        raise ValueError(f"ratings is missing columns: {missing}")
    ratings = ratings.dropna(subset=["userId", "movieId", "rating"]).drop_duplicates(["userId", "movieId"])
    return ratings.reset_index(drop=True), movies.reset_index(drop=True)


def make_synthetic(n_users=400, n_movies=300, seed=0):
    """Synthetic data in MovieLens format with real structure (user archetypes,
    movie genres, biases, popularity skew) so models can be sanity-tested offline."""
    rng = np.random.default_rng(seed)
    G = len(GENRES_MOCK)
    movie_genres = np.zeros((n_movies, G), dtype=bool)
    for m in range(n_movies):
        movie_genres[m, rng.choice(G, size=rng.integers(1, 4), replace=False)] = True
    archetypes = rng.dirichlet(np.full(G, 0.25), size=5)
    user_arch = rng.integers(0, 5, n_users)
    affinity = archetypes[user_arch] + rng.dirichlet(np.full(G, 1.0), size=n_users) * 0.2
    bu = rng.normal(0, 0.35, n_users)
    bi = rng.normal(0, 0.5, n_movies)
    pop = 1.0 / np.arange(1, n_movies + 1) ** 0.6
    rng.shuffle(pop)
    rows = []
    for u in range(n_users):
        n_r = int(np.clip(rng.lognormal(3.4, 0.6), 12, n_movies))
        aff = movie_genres @ affinity[u] / movie_genres.sum(1)
        p = pop * (0.3 + aff / aff.mean())
        items = rng.choice(n_movies, size=n_r, replace=False, p=p / p.sum())
        z = (aff[items] - aff.mean()) / aff.std()
        r = 3.4 + 1.1 * z + bu[u] + bi[items] + rng.normal(0, 0.4, n_r)
        r = np.clip(np.round(r * 2) / 2, 0.5, 5.0)
        for i, v in zip(items, r):
            rows.append((u + 1, i + 1, v, 1_000_000 + int(rng.integers(0, 10**7))))
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    movies = pd.DataFrame({
        "movieId": np.arange(1, n_movies + 1),
        "title": [f"Movie {i} ({1980 + i % 40})" for i in range(1, n_movies + 1)],
        "genres": ["|".join(np.array(GENRES_MOCK)[movie_genres[m]]) for m in range(n_movies)],
    })
    return ratings, movies


def index_ids(ratings):
    """Map raw ids to dense 0..n-1 indices. Returns (ratings_with_idx, user_ids, movie_ids)."""
    user_ids = np.sort(ratings["userId"].unique())
    movie_ids = np.sort(ratings["movieId"].unique())
    out = ratings.copy()
    out["u"] = np.searchsorted(user_ids, out["userId"].to_numpy())
    out["i"] = np.searchsorted(movie_ids, out["movieId"].to_numpy())
    return out, user_ids, movie_ids


def split_ratings(ratings, test_frac=0.2, min_user_ratings=5, seed=42):
    """Per-user random hold-out. Users with fewer than min_user_ratings stay entirely in train.
    Returns (train, test) as disjoint DataFrames."""
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(ratings), dtype=bool)
    for _, idx in ratings.groupby("u").indices.items():
        if len(idx) >= min_user_ratings:
            n_test = max(1, int(round(len(idx) * test_frac)))
            is_test[rng.choice(idx, size=n_test, replace=False)] = True
    return ratings[~is_test].reset_index(drop=True), ratings[is_test].reset_index(drop=True)

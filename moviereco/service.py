"""Recommendation service used by the web app: trains on all ratings and serves new-user (fold-in) recommendations."""
import re

import numpy as np
import pandas as pd

from .data import index_ids
from .mining import genre_matrix
from .models import ContentGenre, ImplicitSVD, ItemKNN, UserKNN

METHODS = ["Item-based CF", "User-based CF", "Implicit SVD", "Genre content"]


def _z(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-9)


class MovieService:
    def __init__(self, ratings, movies, svd_factors=10, knn_k=40):
        self.ratings, self.user_ids, self.movie_ids = index_ids(ratings)
        self.n_users, self.n_items = len(self.user_ids), len(self.movie_ids)
        mv = movies.drop_duplicates("movieId").set_index("movieId").reindex(self.movie_ids)
        self.titles = mv["title"].fillna("Unknown").tolist()
        self.genres = mv["genres"].fillna("(no genres listed)").tolist()
        self.G, self.genre_names = genre_matrix(movies, self.movie_ids)
        self.counts = np.bincount(self.ratings["i"], minlength=self.n_items)
        self.item_mean = (self.ratings.groupby("i")["rating"].mean().reindex(range(self.n_items))).to_numpy()
        self.models = {
            "Item-based CF": ItemKNN(k=knn_k).fit(self.ratings, self.n_users, self.n_items),
            "User-based CF": UserKNN(k=knn_k).fit(self.ratings, self.n_users, self.n_items),
            "Implicit SVD": ImplicitSVD(n_factors=svd_factors).fit(self.ratings, self.n_users, self.n_items),
            "Genre content": ContentGenre(self.G).fit(self.ratings, self.n_users, self.n_items),
        }
        self.title_to_idx = {t: i for i, t in enumerate(self.titles)}

    # ---- lookups -------------------------------------------------------
    def find_movie(self, text):
        """Best title match for free text (case-insensitive substring, most-rated first)."""
        t = re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()
        if not t:
            return None
        hits = [i for i, x in enumerate(self.titles) if t in re.sub(r"[^a-z0-9 ]", "", x.lower())]
        return max(hits, key=lambda i: self.counts[i]) if hits else None

    # ---- recommendation --------------------------------------------------
    def validate(self, rated):
        """rated: {title: rating}. Returns {item_idx: rating} or raises ValueError with a readable message."""
        if not rated:
            raise ValueError("Pick at least one movie and rate it.")
        out = {}
        for t, r in rated.items():
            if t not in self.title_to_idx:
                raise ValueError(f"Unknown movie: {t}")
            if not (0.5 <= float(r) <= 5.0):
                raise ValueError(f"Rating for '{t}' must be between 0.5 and 5.")
            out[self.title_to_idx[t]] = float(r)
        return out

    def scores(self, rated_idx, method, content_weight=0.0):
        s = self.models[method].score_new(rated_idx)
        if content_weight > 0 and method != "Genre content":
            s = (1 - content_weight) * _z(s) + content_weight * _z(self.models["Genre content"].score_new(rated_idx))
        return s

    def recommend(self, rated, method="Item-based CF", n=10, genres=None, min_ratings=10, content_weight=0.0):
        idx = self.validate(rated)
        s = self.scores(idx, method, content_weight).astype(float)
        mask = self.counts < min_ratings
        mask[list(idx)] = True
        if genres:
            gi = [self.genre_names.index(g) for g in genres]
            mask |= self.G[:, gi].sum(1) == 0
        s[mask] = -np.inf
        top = np.argsort(-s)[:n]
        top = [i for i in top if np.isfinite(s[i])]
        df = pd.DataFrame({"rank": range(1, len(top) + 1), "title": [self.titles[i] for i in top],
                           "genres": [self.genres[i] for i in top], "score": [float(s[i]) for i in top],
                           "n_ratings": [int(self.counts[i]) for i in top],
                           "avg_rating": [round(float(self.item_mean[i]), 2) for i in top]})
        df["why"] = [self.explain(i, idx, method) for i in top]
        return df

    def explain(self, item, rated_idx, method):
        if method == "Item-based CF":
            m = self.models[method]
            row = m.S[item]
            cands = [(abs(row[0, j]) * 1.0, j) for j in rated_idx if row[0, j] != 0]
            if cands:
                _, j = max(cands)
                return f"similar to '{self.titles[j]}' (you rated {rated_idx[j]:g})"
            return "baseline popularity/quality (no close neighbour among your movies)"
        if method == "Genre content":
            fav = {g for j, r in rated_idx.items() if r >= 4 for g, v in zip(self.genre_names, self.G[j]) if v}
            share = [g for g, v in zip(self.genre_names, self.G[item]) if v and g in fav]
            return "matches your liked genres: " + ", ".join(share) if share else "genre profile match"
        if method == "User-based CF":
            return "liked by users with taste similar to yours"
        return "frequently rated by people who rated your movies"

    def compare(self, a, b, k=10):
        """What-if comparison of two recommendation DataFrames: rank movement and overlap."""
        m = a[["title", "rank"]].merge(b[["title", "rank"]], on="title", how="outer", suffixes=("_original", "_modified"))
        m["status"] = np.where(m["rank_original"].isna(), "new", np.where(m["rank_modified"].isna(), "dropped", "kept"))
        m["rank_change"] = m["rank_original"] - m["rank_modified"]  # positive = moved up
        overlap = len(set(a["title"]) & set(b["title"])) / max(1, min(len(a), len(b)))
        return m.sort_values(["rank_modified", "rank_original"]), overlap

    def similar_movies(self, title_idx, n=10, min_ratings=10):
        m = self.models["Item-based CF"]
        row = m.S[title_idx].toarray().ravel()
        row[self.counts < min_ratings] = -np.inf
        row[title_idx] = -np.inf
        top = np.argsort(-row)[:n]
        return pd.DataFrame({"title": [self.titles[i] for i in top], "similarity": [float(row[i]) for i in top]})

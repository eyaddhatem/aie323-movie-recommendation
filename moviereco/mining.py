"""Audience mining: genre profiles, user segmentation, genre association rules."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize


def genre_matrix(movies, movie_ids):
    """Binary (n_items x n_genres) matrix aligned with movie_ids. Returns (matrix, genre_names)."""
    g = movies.set_index("movieId")["genres"].reindex(movie_ids).fillna("(no genres listed)")
    lists = g.str.split("|")
    names = sorted({x for l in lists for x in l if x != "(no genres listed)"})
    col = {n: j for j, n in enumerate(names)}
    M = np.zeros((len(movie_ids), len(names)), dtype=float)
    for r, l in enumerate(lists):
        for x in l:
            if x in col:
                M[r, col[x]] = 1.0
    return M, names


def user_genre_counts(ratings, G, n_users, liked_threshold=4.0):
    """Per-user counts of liked movies per genre (falls back to all ratings if a user liked nothing)."""
    liked = ratings[ratings["rating"] >= liked_threshold]
    def counts(df):
        X = np.zeros((n_users, G.shape[1]))
        np.add.at(X, df["u"].to_numpy(), G[df["i"].to_numpy()])
        return X
    X = counts(liked)
    empty = X.sum(1) == 0
    if empty.any():
        X[empty] = counts(ratings)[empty]
    return X


def segment_users(counts, k_range=range(2, 9), seed=0):
    """KMeans on mean-centred genre shares (cosine geometry). Picks k by silhouette.
    Returns (labels, best_k, silhouette_by_k)."""
    shares = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    X = normalize(shares - shares.mean(0))
    sil = {}
    best = (None, -2, None)
    for k in k_range:
        if k >= len(X):
            break
        lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
        if len(set(lab)) < 2:
            continue
        s = silhouette_score(X, lab)
        sil[k] = float(s)
        if s > best[1]:
            best = (k, s, lab)
    return best[2], best[0], sil


def profile_segments(labels, counts, genre_names, ratings):
    """One row per segment: size, mean rating, activity, top over-indexing genres (lift vs everyone)."""
    shares = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    overall = shares.mean(0)
    per_user = ratings.groupby("u")["rating"].agg(["mean", "size"]).reindex(range(len(labels)))
    rows = []
    for c in sorted(set(labels)):
        m = labels == c
        lift = shares[m].mean(0) / np.maximum(overall, 1e-9)
        top = np.argsort(-lift)[:3]
        rows.append({"segment": int(c), "users": int(m.sum()), "pct_users": float(m.mean()),
                     "mean_rating": float(per_user["mean"][m].mean()),
                     "mean_n_ratings": float(per_user["size"][m].mean()),
                     "top_genres": ", ".join(f"{genre_names[j]} ({lift[j]:.2f}x)" for j in top)})
    return pd.DataFrame(rows)


def genre_association_rules(counts, genre_names, min_likes=5, min_support=0.05):
    """User 'likes' a genre if they liked >= min_likes movies in it. Pairwise rules with
    support, confidence, lift (both directions)."""
    B = (counts >= min_likes).astype(float)
    n = len(B)
    co = B.T @ B
    sup = B.mean(0)
    rows = []
    for a in range(B.shape[1]):
        for b in range(B.shape[1]):
            if a == b or sup[a] == 0 or sup[b] == 0:
                continue
            s = co[a, b] / n
            if s >= min_support:
                rows.append({"if_likes": genre_names[a], "then_likes": genre_names[b], "support": s,
                             "confidence": s / sup[a], "lift": s / (sup[a] * sup[b])})
    cols = ["if_likes", "then_likes", "support", "confidence", "lift"]
    return pd.DataFrame(rows, columns=cols).sort_values("lift", ascending=False).reset_index(drop=True)

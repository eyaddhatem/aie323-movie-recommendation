"""Exploratory analysis: 12 figures + a dict of computed facts used for written interpretations."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .mining import genre_matrix


def _year(title):
    return pd.to_numeric(title.str.extract(r"\((\d{4})\)\s*$")[0], errors="coerce")


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def run_eda(ratings, movies, out_dir):
    """ratings must contain userId, movieId, rating, timestamp (index columns optional)."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    r = ratings.merge(movies[["movieId", "title", "genres"]], on="movieId", how="left")
    n_u, n_i = r["userId"].nunique(), r["movieId"].nunique()
    per_user = r.groupby("userId")["rating"].agg(["size", "mean"])
    per_item = r.groupby("movieId")["rating"].agg(["size", "mean"])
    facts = {"n_ratings": len(r), "n_users": n_u, "n_movies": n_i,
             "sparsity": 1 - len(r) / (n_u * n_i), "mean_rating": r["rating"].mean(),
             "median_ratings_per_user": per_user["size"].median(), "median_ratings_per_movie": per_item["size"].median(),
             "pct_movies_under_5_ratings": float((per_item["size"] < 5).mean()),
             "gini_movie_popularity": gini(per_item["size"]), "gini_user_activity": gini(per_user["size"]),
             "pct_ratings_top1pct_movies": float(per_item["size"].nlargest(max(1, n_i // 100)).sum() / len(r))}
    figs = []

    def save(fig, name):
        fig.tight_layout(); fig.savefig(out / name, dpi=110); plt.close(fig); figs.append(name)

    fig, ax = plt.subplots(figsize=(6, 4)); r["rating"].value_counts().sort_index().plot.bar(ax=ax, color="#4c72b0")
    ax.set(title="1. Rating distribution", xlabel="rating", ylabel="count"); save(fig, "01_rating_distribution.png")

    fig, ax = plt.subplots(figsize=(6, 4)); ax.hist(per_user["size"], bins=50, color="#55a868"); ax.set_yscale("log")
    ax.set(title="2. Ratings per user (log y)", xlabel="ratings given", ylabel="users"); save(fig, "02_ratings_per_user.png")

    fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(np.sort(per_item["size"].to_numpy())[::-1]); ax.set_yscale("log")
    ax.set(title="3. Long tail: ratings per movie", xlabel="movie rank", ylabel="ratings (log)"); save(fig, "03_long_tail.png")

    fig, ax = plt.subplots(figsize=(6, 4)); ax.hist(per_user["mean"], bins=40, color="#c44e52")
    ax.set(title="4. Mean rating per user", xlabel="mean rating", ylabel="users"); save(fig, "04_user_mean_rating.png")

    fig, ax = plt.subplots(figsize=(6, 4)); ax.scatter(per_item["size"], per_item["mean"], s=4, alpha=.4); ax.set_xscale("log")
    ax.set(title="5. Movie popularity vs mean rating", xlabel="ratings (log)", ylabel="mean rating"); save(fig, "05_popularity_vs_rating.png")
    facts["corr_log_popularity_mean_rating"] = float(np.corrcoef(np.log(per_item["size"]), per_item["mean"])[0, 1])

    G, names = genre_matrix(movies, np.sort(movies["movieId"].unique()))
    gm = movies.drop_duplicates("movieId").sort_values("movieId")
    exploded = r.assign(genre=r["genres"].fillna("").str.split("|")).explode("genre")
    exploded = exploded[exploded["genre"].isin(names)]
    g_stats = exploded.groupby("genre")["rating"].agg(["size", "mean"]).sort_values("size")
    facts["top_genre_by_ratings"] = g_stats.index[-1]
    facts["highest_rated_genre"] = g_stats["mean"].idxmax(); facts["lowest_rated_genre"] = g_stats["mean"].idxmin()
    fig, ax = plt.subplots(figsize=(6, 5)); g_stats["size"].plot.barh(ax=ax, color="#8172b2")
    ax.set(title="6. Ratings per genre", xlabel="ratings"); save(fig, "06_ratings_per_genre.png")

    fig, ax = plt.subplots(figsize=(6, 5)); g_stats["mean"].sort_values().plot.barh(ax=ax, color="#ccb974")
    ax.set(title="7. Mean rating per genre", xlabel="mean rating", xlim=(g_stats["mean"].min() - .2, g_stats["mean"].max() + .1))
    save(fig, "07_mean_rating_per_genre.png")

    ym = r.assign(year=_year(r["title"])).dropna(subset=["year"]).groupby("year")["rating"].agg(["size", "mean"])
    ym = ym[ym["size"] >= 20]
    fig, ax = plt.subplots(figsize=(7, 4)); ax.plot(ym.index, ym["mean"]); ax.set(title="8. Mean rating by movie release year", xlabel="year", ylabel="mean rating")
    save(fig, "08_rating_by_release_year.png")

    if "timestamp" in r:
        t = pd.to_datetime(r["timestamp"], unit="s").dt.year.value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(7, 4)); t.plot.bar(ax=ax, color="#64b5cd"); ax.set(title="9. Ratings per calendar year", ylabel="ratings")
        save(fig, "09_ratings_over_time.png")
        facts["peak_rating_year"] = int(t.idxmax())

    co = (G > 0).T.astype(float) @ (G > 0).astype(float)
    fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(np.log1p(co), cmap="viridis")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=80, fontsize=7); ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    ax.set_title("10. Genre co-occurrence (log counts)"); fig.colorbar(im); save(fig, "10_genre_cooccurrence.png")

    cum = np.cumsum(np.sort(per_item["size"].to_numpy())[::-1]) / len(r)
    fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(np.arange(1, len(cum) + 1) / len(cum), cum); ax.plot([0, 1], [0, 1], "--", c="grey")
    ax.set(title="11. Cumulative share of ratings by top movies", xlabel="fraction of movies", ylabel="fraction of ratings"); save(fig, "11_cumulative_popularity.png")

    top_u = per_user["size"].nlargest(min(60, n_u)).index; top_i = per_item["size"].nlargest(min(80, n_i)).index
    sub = r[r["userId"].isin(top_u) & r["movieId"].isin(top_i)]
    mat = sub.pivot_table(index="userId", columns="movieId", values="rating")
    fig, ax = plt.subplots(figsize=(7, 5)); ax.imshow(mat.notna(), aspect="auto", cmap="Greys")
    ax.set(title="12. Interaction matrix (60 most active users x 80 most rated movies)", xlabel="movies", ylabel="users"); save(fig, "12_interaction_matrix.png")
    facts["density_top_block"] = float(mat.notna().to_numpy().mean())
    return facts, figs

"""End-to-end pipeline: python run.py --data-dir data/ml-latest-small   (or --synthetic for a smoke test)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from moviereco.data import index_ids, load_movielens, make_synthetic, split_ratings
from moviereco.evaluation import ranking_metrics, rating_metrics
from moviereco.mining import genre_association_rules, genre_matrix, profile_segments, segment_users, user_genre_counts
from moviereco.models import BiasBaseline, ImplicitSVD, ItemKNN, Popularity, SVDRecommender


def tune_factors(train, n_users, n_items, k_top, grid=(5, 10, 20, 50), seed=0):
    """Pick n_factors on a validation split carved from TRAIN only (test is never touched)."""
    inner_tr, val = split_ratings(train, seed=seed)
    best = {}
    for cls, metric, sign in [(SVDRecommender, "RMSE", -1), (ImplicitSVD, f"NDCG@{k_top}", 1)]:
        scores = {}
        for f in grid:
            m = cls(n_factors=f).fit(inner_tr, n_users, n_items)
            scores[f] = (rating_metrics(m, val) if metric == "RMSE"
                         else ranking_metrics(m, inner_tr, val, n_users, n_items, k=k_top))[metric]
        best[cls.__name__] = max(scores, key=lambda f: sign * scores[f])
        print(f"{cls.__name__}: validation {metric} by factors {scores} -> {best[cls.__name__]}")
    return best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/ml-latest-small")
    ap.add_argument("--synthetic", action="store_true", help="use generated data instead of MovieLens")
    ap.add_argument("--out", default="results")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ratings, movies = make_synthetic() if args.synthetic else load_movielens(args.data_dir)
    ratings, user_ids, movie_ids = index_ids(ratings)
    n_users, n_items = len(user_ids), len(movie_ids)
    print(f"{len(ratings)} ratings, {n_users} users, {n_items} movies, "
          f"sparsity {1 - len(ratings) / (n_users * n_items):.4f}")

    train, test = split_ratings(ratings, seed=args.seed)
    print(f"train {len(train)}  test {len(test)}")

    best = tune_factors(train, n_users, n_items, args.k)
    models = [Popularity(), BiasBaseline(), ItemKNN(k=40),
              SVDRecommender(n_factors=best["SVDRecommender"]), ImplicitSVD(n_factors=best["ImplicitSVD"])]
    rows = []
    for m in models:
        m.fit(train, n_users, n_items)
        row = {"model": m.name}
        row.update(rating_metrics(m, test) if m.predicts_ratings else {"RMSE": np.nan, "MAE": np.nan})
        row.update(ranking_metrics(m, train, test, n_users, n_items, k=args.k))
        rows.append(row)
        print(row)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "model_metrics.csv", index=False)

    G, genre_names = genre_matrix(movies, movie_ids)
    counts = user_genre_counts(ratings, G, n_users)
    labels, best_k, sil = segment_users(counts)
    segs = profile_segments(labels, counts, genre_names, ratings)
    segs.to_csv(out / "audience_segments.csv", index=False)
    rules = genre_association_rules(counts, genre_names)
    rules.to_csv(out / "genre_rules.csv", index=False)
    pd.DataFrame({"userId": user_ids, "segment": labels}).to_csv(out / "user_segments.csv", index=False)
    print(f"best k={best_k}, silhouette by k={sil}")
    print(segs.to_string(index=False))
    print(rules.head(10).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ratings["rating"].value_counts().sort_index().plot.bar(ax=ax[0], title="Rating distribution")
    ax[1].plot(np.sort(np.bincount(ratings["i"]))[::-1]); ax[1].set_yscale("log")
    ax[1].set_title("Long tail: ratings per movie")
    metrics.set_index("model")[[f"NDCG@{args.k}", f"Recall@{args.k}"]].plot.bar(ax=ax[2], title="Top-N quality")
    plt.tight_layout(); fig.savefig(out / "overview.png", dpi=120); plt.close(fig)

    shares = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    lift = np.array([shares[labels == c].mean(0) / np.maximum(shares.mean(0), 1e-9) for c in sorted(set(labels))])
    fig, ax = plt.subplots(figsize=(1 + 0.7 * len(genre_names), 1 + 0.6 * len(lift)))
    im = ax.imshow(lift, cmap="RdBu_r", vmin=0, vmax=2)
    ax.set_xticks(range(len(genre_names))); ax.set_xticklabels(genre_names, rotation=70, ha="right")
    ax.set_yticks(range(len(lift))); ax.set_ylabel("segment"); ax.set_title("Genre lift by audience segment")
    fig.colorbar(im); plt.tight_layout(); fig.savefig(out / "segment_genre_lift.png", dpi=120); plt.close(fig)
    return metrics, segs, rules


if __name__ == "__main__":
    main()

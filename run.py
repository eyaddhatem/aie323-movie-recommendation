"""End-to-end pipeline: python run.py --data-dir data/ml-latest-small   (or --synthetic for a smoke test)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from moviereco.data import index_ids, load_movielens, make_synthetic, split_ratings
from moviereco.eda import run_eda
from moviereco.evaluation import cold_start_breakdown, diversity_novelty, ranking_metrics, rating_metrics, top_n_lists
from moviereco.mining import genre_association_rules, genre_matrix, profile_segments, segment_users, user_genre_counts
from moviereco.models import BiasBaseline, ContentGenre, ImplicitSVD, ItemKNN, Popularity, SVDRecommender, UserKNN


def tune_factors(train, n_users, n_items, k_top, grid=(5, 10, 20, 50), seed=0):
    """Pick n_factors on a validation split carved from TRAIN only (test is never touched)."""
    inner_tr, val = split_ratings(train, seed=seed)
    best, log = {}, []
    for cls, metric, sign in [(SVDRecommender, "RMSE", -1), (ImplicitSVD, f"NDCG@{k_top}", 1)]:
        scores = {}
        for f in grid:
            m = cls(n_factors=f).fit(inner_tr, n_users, n_items)
            scores[f] = (rating_metrics(m, val) if metric == "RMSE"
                         else ranking_metrics(m, inner_tr, val, n_users, n_items, k=k_top))[metric]
            log.append({"model": cls.__name__, "n_factors": f, "metric": metric, "validation_value": scores[f]})
        best[cls.__name__] = max(scores, key=lambda f: sign * scores[f])
        print(f"{cls.__name__}: validation {metric} by factors {scores} -> {best[cls.__name__]}")
    return best, pd.DataFrame(log)


def tune_knn(cls, train, n_users, n_items, k_top, grid=(20, 40, 80), seed=0):
    inner_tr, val = split_ratings(train, seed=seed)
    sc = {k: rating_metrics(cls(k=k).fit(inner_tr, n_users, n_items), val)["RMSE"] for k in grid}
    best = min(sc, key=sc.get)
    print(f"{cls.__name__}: validation RMSE by k {sc} -> {best}")
    return best, pd.DataFrame([{"model": cls.__name__, "k": k, "validation_RMSE": v} for k, v in sc.items()])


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

    raw_ratings, movies = make_synthetic() if args.synthetic else load_movielens(args.data_dir)
    facts, figs = run_eda(raw_ratings, movies, out / "eda")
    ratings, user_ids, movie_ids = index_ids(raw_ratings)
    n_users, n_items = len(user_ids), len(movie_ids)
    print(f"{len(ratings)} ratings, {n_users} users, {n_items} movies, sparsity {facts['sparsity']:.4f}")

    train, test = split_ratings(ratings, seed=args.seed)
    print(f"train {len(train)}  test {len(test)}")
    G, genre_names = genre_matrix(movies, movie_ids)

    best_f, tune_log = tune_factors(train, n_users, n_items, args.k)
    k_item, log_i = tune_knn(ItemKNN, train, n_users, n_items, args.k)
    k_user, log_u = tune_knn(UserKNN, train, n_users, n_items, args.k)
    pd.concat([tune_log, log_i, log_u]).to_csv(out / "tuning_log.csv", index=False)

    models = [Popularity(), BiasBaseline(), ContentGenre(G), UserKNN(k=k_user), ItemKNN(k=k_item),
              SVDRecommender(n_factors=best_f["SVDRecommender"]), ImplicitSVD(n_factors=best_f["ImplicitSVD"])]
    item_counts = np.bincount(train["i"], minlength=n_items)
    sample_users = np.random.default_rng(0).choice(n_users, size=min(300, n_users), replace=False)
    rows, div_rows, cold_rows = [], [], []
    for m in models:
        m.fit(train, n_users, n_items)
        row = {"model": m.name}
        row.update(rating_metrics(m, test) if m.predicts_ratings else {"RMSE": np.nan, "MAE": np.nan})
        row.update(ranking_metrics(m, train, test, n_users, n_items, k=args.k))
        rows.append(row)
        div_rows.append({"model": m.name, **diversity_novelty(top_n_lists(m, train, n_users, n_items, sample_users, args.k), G, item_counts, n_users)})
        for c in cold_start_breakdown(m, train, test, n_users, n_items, k=args.k):
            cold_rows.append({"model": m.name, **c})
        print(row)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "model_metrics.csv", index=False)
    pd.DataFrame(div_rows).to_csv(out / "diversity_novelty.csv", index=False)
    pd.DataFrame(cold_rows).to_csv(out / "cold_start.csv", index=False)

    # item cold-start: share of test ratings whose movie has < 5 training ratings
    test_item_cnt = item_counts[test["i"].to_numpy()]
    facts["pct_test_ratings_on_cold_items_lt5"] = float((test_item_cnt < 5).mean())
    facts["pct_test_ratings_on_unseen_items"] = float((test_item_cnt == 0).mean())

    counts = user_genre_counts(ratings, G, n_users)
    labels, best_k, sil = segment_users(counts)
    segs = profile_segments(labels, counts, genre_names, ratings)
    segs.to_csv(out / "audience_segments.csv", index=False)
    rules = genre_association_rules(counts, genre_names)
    rules.to_csv(out / "genre_rules.csv", index=False)
    pd.DataFrame({"userId": user_ids, "segment": labels}).to_csv(out / "user_segments.csv", index=False)
    facts.update({"best_k_segments": int(best_k), "silhouette_by_k": sil})
    json.dump({k: (v.item() if hasattr(v, "item") else v) for k, v in facts.items()}, open(out / "facts.json", "w"), indent=2, default=str)
    print(f"best k={best_k}, silhouette by k={sil}")
    print(segs.to_string(index=False))
    print(rules.head(10).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    metrics.set_index("model")[[f"NDCG@{args.k}", f"Recall@{args.k}"]].plot.bar(ax=ax[0], title="Top-N quality")
    metrics.dropna(subset=["RMSE"]).set_index("model")[["RMSE", "MAE"]].plot.bar(ax=ax[1], title="Rating prediction error")
    plt.tight_layout(); fig.savefig(out / "model_comparison.png", dpi=120); plt.close(fig)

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

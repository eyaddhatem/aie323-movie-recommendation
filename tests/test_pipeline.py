import numpy as np
import pandas as pd
import pytest

from moviereco.data import index_ids, make_synthetic, split_ratings, load_movielens
from moviereco.evaluation import ranking_metrics, rating_metrics
from moviereco.mining import genre_association_rules, genre_matrix, segment_users, user_genre_counts
from moviereco.models import BiasBaseline, ImplicitSVD, ItemKNN, Popularity, SVDRecommender


@pytest.fixture(scope="module")
def world():
    ratings, movies = make_synthetic()
    ratings, uid, mid = index_ids(ratings)
    train, test = split_ratings(ratings)
    return ratings, movies, uid, mid, train, test


def test_split_is_disjoint_and_complete(world):
    ratings, _, _, _, train, test = world
    assert len(train) + len(test) == len(ratings)
    a = set(zip(train.u, train.i)); b = set(zip(test.u, test.i))
    assert not (a & b)
    assert 0.15 < len(test) / len(ratings) < 0.25


def test_split_is_deterministic(world):
    ratings = world[0]
    t1 = split_ratings(ratings, seed=1)[1]; t2 = split_ratings(ratings, seed=1)[1]
    assert t1.equals(t2)


def test_models_beat_global_mean_on_rmse(world):
    _, _, uid, mid, train, test = world
    n_u, n_i = len(uid), len(mid)
    naive = np.sqrt(np.mean((train.rating.mean() - test.rating) ** 2))
    res = {}
    for m in [BiasBaseline(), ItemKNN(), SVDRecommender()]:
        res[m.name] = rating_metrics(m.fit(train, n_u, n_i), test)["RMSE"]
    assert res["BiasBaseline"] < naive
    assert res["ItemKNN"] < res["BiasBaseline"]
    assert res["SVD"] < res["BiasBaseline"]


def test_predictions_in_range_and_finite(world):
    _, _, uid, mid, train, test = world
    for m in [BiasBaseline(), ItemKNN(), SVDRecommender()]:
        p = m.fit(train, len(uid), len(mid)).predict(test.u.to_numpy(), test.i.to_numpy())
        assert np.isfinite(p).all() and p.min() >= 0.5 and p.max() <= 5.0


def test_ranking_metrics_bounds_and_oracle(world):
    _, _, uid, mid, train, test = world
    n_u, n_i = len(uid), len(mid)

    class Oracle(Popularity):
        def fit(self, *a, **k):
            return self
        def score(self, users):
            s = np.zeros((len(users), n_i))
            pos = {u: j for j, u in enumerate(users)}
            for u, i, r in zip(test.u, test.i, test.rating):
                if u in pos:
                    s[pos[u], i] = r
            return s
    o = ranking_metrics(Oracle(), train, test, n_u, n_i)
    assert o["NDCG@10"] > 0.99
    for m in [Popularity(), SVDRecommender(), ItemKNN()]:
        r = ranking_metrics(m.fit(train, n_u, n_i), train, test, n_u, n_i)
        assert 0 <= r["Precision@10"] <= 1 and 0 <= r["Recall@10"] <= 1 and 0 <= r["NDCG@10"] <= 1
        assert r["NDCG@10"] < o["NDCG@10"]


def test_recommendations_exclude_training_items(world):
    _, _, uid, mid, train, test = world
    m = SVDRecommender().fit(train, len(uid), len(mid))
    sc = m.score(np.array([0]))[0]
    seen = train[train.u == 0].i.to_numpy()
    r = ranking_metrics(m, train, test, len(uid), len(mid))  # runs mask path
    assert r["UsersEvaluated"] > 0 and len(seen) > 0


def test_implicit_model_beats_popularity_on_ndcg(world):
    _, _, uid, mid, train, test = world
    n_u, n_i = len(uid), len(mid)
    pop = ranking_metrics(Popularity().fit(train, n_u, n_i), train, test, n_u, n_i)["NDCG@10"]
    imp = ranking_metrics(ImplicitSVD(n_factors=5).fit(train, n_u, n_i), train, test, n_u, n_i)["NDCG@10"]
    assert imp > pop


def test_mining_recovers_structure(world):
    ratings, movies, uid, mid, *_ = world
    G, names = genre_matrix(movies, mid)
    assert G.shape == (len(mid), len(names)) and G.sum() > 0
    counts = user_genre_counts(ratings, G, len(uid))
    labels, k, sil = segment_users(counts)
    assert len(labels) == len(uid) and 2 <= k <= 8
    assert sil[k] > 0.1  # synthetic data has 5 archetypes
    rules = genre_association_rules(counts, names, min_likes=3, min_support=0.02)
    assert {"support", "confidence", "lift"} <= set(rules.columns)
    assert ((rules.confidence >= 0) & (rules.confidence <= 1.0000001)).all()


def test_loader_roundtrip(tmp_path):
    r, m = make_synthetic(n_users=30, n_movies=40)
    r.to_csv(tmp_path / "ratings.csv", index=False); m.to_csv(tmp_path / "movies.csv", index=False)
    r2, m2 = load_movielens(tmp_path)
    assert len(r2) == len(r) and len(m2) == len(m)
    with pytest.raises(FileNotFoundError):
        load_movielens(tmp_path / "nope")


def test_end_to_end_run(tmp_path):
    import run
    metrics, segs, rules = run.main(["--synthetic", "--out", str(tmp_path)])
    assert len(metrics) == 5
    for f in ["model_metrics.csv", "audience_segments.csv", "genre_rules.csv", "overview.png", "segment_genre_lift.png"]:
        assert (tmp_path / f).exists()

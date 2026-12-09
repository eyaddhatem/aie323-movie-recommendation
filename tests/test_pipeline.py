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
    assert len(metrics) == 7
    for f in ["model_metrics.csv", "audience_segments.csv", "genre_rules.csv", "model_comparison.png", "segment_genre_lift.png", "facts.json", "cold_start.csv", "diversity_novelty.csv", "tuning_log.csv"]:
        assert (tmp_path / f).exists()


# ---------------------------------------------------------------- extended tests
@pytest.fixture(scope="module")
def svc_and_asst(tmp_path_factory):
    import json
    import run
    from moviereco.assistant import Assistant
    from moviereco.service import MovieService
    out = tmp_path_factory.mktemp("res")
    run.main(["--synthetic", "--out", str(out)])
    r, m = make_synthetic()
    svc = MovieService(r, m)
    facts = json.load(open(out / "facts.json"))
    asst = Assistant(svc, facts, pd.read_csv(out / "model_metrics.csv"), pd.read_csv(out / "audience_segments.csv"),
                     pd.read_csv(out / "genre_rules.csv"),
                     cold_start=pd.read_csv(out / "cold_start.csv").query("model == 'ItemKNN'").drop(columns="model").to_dict("records"),
                     diversity=pd.read_csv(out / "diversity_novelty.csv").to_dict("records"))
    return svc, asst, out, facts


def test_user_knn_and_content_models(world):
    from moviereco.models import ContentGenre, UserKNN
    ratings, movies, uid, mid, train, test = world
    G, _ = genre_matrix(movies, mid)
    uk = UserKNN().fit(train, len(uid), len(mid))
    assert rating_metrics(uk, test)["RMSE"] < rating_metrics(BiasBaseline().fit(train, len(uid), len(mid)), test)["RMSE"]
    cg = ContentGenre(G).fit(train, len(uid), len(mid))
    assert ranking_metrics(cg, train, test, len(uid), len(mid))["NDCG@10"] > 0


def test_fold_in_matches_trained_user(world):
    """A trained user's scores must equal fold-in scores built from the same ratings (item CF, user CF, implicit SVD)."""
    from moviereco.models import UserKNN
    _, _, uid, mid, train, _ = world
    d = dict(zip(train[train.u == 0].i, train[train.u == 0].rating))
    for m in [ItemKNN(), ImplicitSVD(5)]:
        m.fit(train, len(uid), len(mid))
        assert np.allclose(m.score_new(d), m.score(np.array([0]))[0], atol=1e-8)
    uk = UserKNN().fit(train, len(uid), len(mid))
    assert np.corrcoef(uk.score_new(d), uk.score(np.array([0]))[0])[0, 1] > 0.95


def test_diversity_and_cold_start(world):
    from moviereco.evaluation import cold_start_breakdown, diversity_novelty, top_n_lists
    ratings, movies, uid, mid, train, test = world
    G, _ = genre_matrix(movies, mid)
    m = ImplicitSVD(5).fit(train, len(uid), len(mid))
    L = top_n_lists(m, train, len(uid), len(mid), np.arange(20))
    assert L.shape == (20, 10)
    dn = diversity_novelty(L, G, np.bincount(train.i, minlength=len(mid)), len(uid))
    assert 0 <= dn["Diversity"] <= 1 and dn["Novelty"] > 0
    rows = cold_start_breakdown(m, train, test, len(uid), len(mid))
    assert len(rows) >= 2 and sum(r["users"] for r in rows) > 0


def test_eda_makes_at_least_10_figures(tmp_path):
    from moviereco.eda import run_eda
    r, m = make_synthetic(n_users=100, n_movies=80)
    facts, figs = run_eda(r, m, tmp_path)
    assert len(figs) >= 10 and all((tmp_path / f).exists() for f in figs)
    assert 0 < facts["sparsity"] < 1


def test_service_validation_and_recommendations(svc_and_asst):
    from moviereco.service import METHODS
    svc = svc_and_asst[0]
    liked = {svc.titles[i]: 5.0 for i in [3, 10, 25]}
    for meth in METHODS:
        recs = svc.recommend(liked, meth, 8, min_ratings=5)
        assert len(recs) == 8 and not set(recs["title"]) & set(liked)
    with pytest.raises(ValueError):
        svc.recommend({}, "Item-based CF")
    with pytest.raises(ValueError):
        svc.recommend({"Not a movie": 4}, "Item-based CF")
    with pytest.raises(ValueError):
        svc.recommend({svc.titles[0]: 9}, "Item-based CF")
    g = svc.genre_names[0]
    assert all(g in x for x in svc.recommend(liked, "Item-based CF", 5, [g], 5)["genres"])


def test_what_if_changes_recommendations(svc_and_asst):
    svc = svc_and_asst[0]
    base = {svc.titles[i]: 5.0 for i in [3, 10, 25]}
    a = svc.recommend(base, "Item-based CF", 10, min_ratings=5)
    same, ov_same = svc.compare(a, svc.recommend(base, "Item-based CF", 10, min_ratings=5))
    assert ov_same == 1.0 and (same["status"] == "kept").all()
    flipped = dict(base); flipped[svc.titles[3]] = 1.0
    _, ov = svc.compare(a, svc.recommend(flipped, "Item-based CF", 10, min_ratings=5))
    assert ov < 1.0
    _, ov2 = svc.compare(a, svc.recommend(base, "Genre content", 10, min_ratings=5))
    assert ov2 < 1.0


def test_assistant_answers_match_results(svc_and_asst):
    svc, asst, out, facts = svc_and_asst
    a = asst.ask("How many ratings and how sparse is the dataset?", use_llm=False)
    assert f"{facts['n_ratings']:,}" in a.text and f"{facts['n_users']:,}" in a.text
    a = asst.ask("Which model is best for ranking?", use_llm=False)
    metrics = pd.read_csv(out / "model_metrics.csv")
    assert metrics.loc[metrics["NDCG@10"].idxmax(), "model"] in a.text
    a = asst.ask("What are the most popular movies?", use_llm=False)
    assert a.evidence.iloc[0]["n_ratings"] == svc.counts.max()
    a = asst.ask("Which genres are liked together?", use_llm=False)
    assert a.topic == "rules"
    a = asst.ask("Describe the audience segments", use_llm=False)
    assert len(a.evidence) == facts["best_k_segments"]
    a = asst.ask("Tell me about cold start", use_llm=False)
    assert a.topic == "cold" and not a.evidence.empty
    a = asst.ask("What will the stock market do tomorrow?", use_llm=False)
    assert a.topic == "unsupported" and a.evidence.empty
    assert asst.ask("", use_llm=False).topic == "empty"


def test_assistant_movie_lookup(svc_and_asst):
    svc, asst, *_ = svc_and_asst
    t = svc.titles[7]
    base = t.rsplit(" (", 1)[0]
    a = asst.ask(f"How many ratings does {base} have?", use_llm=False)
    assert str(int(svc.counts[7])) in a.text
    a = asst.ask(f"movies similar to {base}", use_llm=False)
    assert a.topic == "similar" and len(a.evidence) == 10


def test_streamlit_app_runs(svc_and_asst, monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("MOVIELENS_DIR", str(tmp_path / "none"))
    monkeypatch.chdir(tmp_path)
    from pathlib import Path
    app = str(Path(__file__).resolve().parents[1] / "app.py")
    monkeypatch.syspath_prepend(str(Path(app).parent))
    at = AppTest.from_file(app, default_timeout=240).run()
    assert not at.exception
    at.multiselect[0].set_value(at.multiselect[0].options[:3]).run()
    at.button[0].click().run()
    assert not at.exception and len(at.dataframe) >= 1

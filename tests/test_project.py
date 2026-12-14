"""Run with: python -m pytest -q   (from the repo root). Assistant answers are checked against numbers recomputed independently from the raw files."""
import os, sys, json, re, glob
import numpy as np, pandas as pd, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
from engine import Engine; from assistant import Assistant; from recsys import split_per_user, load, ranking_metrics, Index

@pytest.fixture(scope="module")
def env():
    e = Engine(); return e, Assistant(e)

def nums(s): return [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", s)]

def test_split_is_disjoint_and_covers_everything():
    r, _ = load(os.path.join(ROOT, "data")); tr, va, te = split_per_user(r)
    key = lambda d: set(zip(d.userId, d.movieId))
    assert not (key(tr) & key(va)) and not (key(tr) & key(te)) and not (key(va) & key(te))
    assert len(tr) + len(va) + len(te) == len(r)
    assert set(tr.userId) == set(r.userId)   # every user keeps training data

def test_assistant_q1_overview_matches_raw_csv(env):
    e, a = env; raw = pd.read_csv(os.path.join(ROOT, "data", "ratings.csv"))
    txt, _ = a.answer("How many users, movies and ratings are there and how sparse is the data?")
    n = nums(txt); sparsity = 100 * (1 - len(raw) / (raw.userId.nunique() * raw.movieId.nunique()))
    assert len(raw) in n and raw.userId.nunique() in n and raw.movieId.nunique() in n and any(abs(x - sparsity) < 0.01 for x in n)

def test_assistant_q2_best_ndcg_matches_saved_results(env):
    e, a = env; files = {os.path.basename(f)[5:-5]: json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "results", "test_*.json"))}
    best = max(files, key=lambda k: files[k]["NDCG"]); txt, _ = a.answer("Which model has the best NDCG@10?")
    assert f"Best NDCG@10: {best} ({files[best]['NDCG']:.3f})" in txt

def test_assistant_q3_highest_genre_matches_independent_calc(env):
    e, a = env; r = pd.read_csv(os.path.join(ROOT, "data", "ratings.csv")); m = pd.read_csv(os.path.join(ROOT, "data", "movies.csv"))
    m["g"] = m.genres.str.split("|"); x = r.merge(m[["movieId", "g"]]).explode("g"); x = x[x.g != "(no genres listed)"]
    gm = x.groupby("g").rating.mean(); top = gm.idxmax(); txt, _ = a.answer("Which genre has the highest average rating?")
    assert txt.startswith(f"{top} has the highest mean rating ({gm[top]:.2f}")

def test_assistant_q4_cold_start_count(env):
    e, a = env; raw = pd.read_csv(os.path.join(ROOT, "data", "ratings.csv")); c = raw.groupby("movieId").size()
    txt, _ = a.answer("How many movies have fewer than 5 ratings?"); assert f"{int((c < 5).sum()):,} of" in txt

def test_assistant_refuses_unknown_topic(env):
    _, a = env; txt, ev = a.answer("What will the weather be tomorrow?"); assert ev == "no matching intent"

def test_assistant_q5_similar_movies_equal_itemcf_neighbours(env):
    e, a = env; txt, _ = a.answer("Which movies are most similar to Toy Story?"); mid = e.find_movie("Toy Story")[0][1]
    for t in e.similar(mid, 3).title: assert t in txt

def test_userfoldin_equals_matrix_prediction(env):
    e, _ = env; u = 1; old = e.ucf.lam; e.ucf.lam = 0
    a = e.ucf.predict_user(u); b = e.ucf.scores_from_ratings(e.user_ratings(u), exclude_user=u); e.ucf.lam = old
    assert np.allclose(a, b)

def test_whatif_without_changes_is_identity(env):
    e, _ = env; base = e.user_ratings(5)
    a, b, cmp, ov = e.whatif("UserCF", base, {}); assert ov == 1.0 and (cmp.change == "same").all()

def test_whatif_rating_change_changes_lists(env):
    e, _ = env; base = {e.find_movie("Matrix, The")[0][1]: 5.0, e.find_movie("Alien (1979)")[0][1]: 5.0, e.find_movie("Blade Runner")[0][1]: 4.5}
    a, b, cmp, ov = e.whatif("UserCF", base, {e.find_movie("Matrix, The")[0][1]: 1.0}); assert ov < 1.0

def test_recommendations_exclude_rated_and_respect_min_count(env):
    e, _ = env; base = e.user_ratings(2)
    for m in ["UserCF", "ItemCF", "Content (genre)", "Popularity"]:
        rec = e.recommend(m, base, 10, min_count=20); assert not set(rec.movieId) & set(base) and (rec.n_ratings >= 20).all() and len(rec) == 10

def test_ranking_metrics_perfect_and_empty():
    r, _ = load(os.path.join(ROOT, "data")); tr, va, te = split_per_user(r); ix = Index(r.userId.unique(), r.movieId.unique())
    truth = {u: set(g[g.rating >= 4].movieId.map(ix.i)) for u, g in te.groupby("userId")}
    oracle = lambda u: np.array([1.0 if j in truth[u] else 0.0 for j in range(len(ix.i))])
    m, _ = ranking_metrics(oracle, tr, te, ix, min_count=0); assert m["NDCG"] > 0.99

def test_assistant_movie_stats_match_raw_csv(env):
    e, a = env; raw = pd.read_csv(os.path.join(ROOT, "data", "ratings.csv")); g = raw.groupby("movieId").rating
    txt, _ = a.answer("How many ratings does Toy Story have?")   # used to return the dataset totals instead
    assert txt.startswith("Toy Story (1995)") and g.size()[1] in nums(txt) and round(g.mean()[1], 2) in nums(txt)
    assert "could not find" in a.answer("How many ratings does xyzqq have?")[0]

def test_assistant_genre_cluster_matches_notebook_lift(env):
    e, a = env; txt, _ = a.answer("Which cluster likes horror?")
    prof = pd.read_csv(os.path.join(ROOT, "results", "cluster_profiles.csv"))
    best = prof[prof.top_genres.str.contains("Horror")].cluster.iloc[0]   # notebook's own top-genre table
    assert txt.startswith(f"Horror is most over-represented in cluster {best}")

def test_app_cluster_placement_matches_kmeans_labels(env):
    e, _ = env; r, _ = load(os.path.join(ROOT, "data")); tr, va, _ = split_per_user(r)
    lab = pd.read_csv(os.path.join(ROOT, "results", "user_clusters.csv"), index_col=0).cluster   # k-means labels from the notebook
    got = pd.Series({u: e.closest_cluster(dict(zip(g.movieId, g.rating))) for u, g in pd.concat([tr, va]).groupby("userId")})
    assert (got.reindex(lab.index) == lab).all()   # the app's placement reproduces k-means on the training users

def test_assistant_does_not_claim_models_it_did_not_train(env):
    e, a = env
    for q in ["What is the RMSE of a deep neural network?", "Did you train a random forest?"]:
        assert "did not train" in a.answer(q)[0]

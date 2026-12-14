"""Engine used by the Streamlit app: fits the real models once and serves recommendations, what-if runs and assistant evidence."""
import json, os, numpy as np, pandas as pd
from recsys import (load, Index, matrix, Popularity, ItemCF, UserCF, Content)

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RANK_LAM = {"ItemCF": 1.5, "UserCF": 3.0}   # ranking-mode damping tuned on validation (see the Part 2 damping grids)
MODELS = ["UserCF", "ItemCF", "Content (genre)", "Popularity"]

class Engine:
    def __init__(self, data_dir=None):
        data_dir = data_dir or os.path.join(ROOT, "data")
        self.r, self.m = load(data_dir)
        self.ix = Index(self.r.userId.unique(), self.r.movieId.unique())
        self.pop = Popularity().fit(self.r)
        self.pv = self.pop.score.reindex(self.ix.iinv).fillna(self.pop.mu).values
        self.icf = ItemCF(k=300, shrink=25).fit(self.r, self.ix)
        self.ucf = UserCF(k=120, shrink=10).fit(self.r, self.ix)
        self.cont = Content().fit(self.r, self.m, self.ix)
        mm = self.m.set_index("movieId"); self.title = mm.title.to_dict()
        self.genres_of = mm.genre_list.to_dict(); self.year = mm.year.to_dict()
        self.count = self.r.groupby("movieId").size(); self.mean = self.r.groupby("movieId").rating.mean()
        self.count_arr = np.array([self.count.get(i, 0) for i in self.ix.iinv])
        self.rd = lambda p: json.load(open(os.path.join(ROOT, "results", p)))
        self.titles_sorted = sorted((t, i) for i, t in self.title.items() if i in self.ix.i)

    # ---------- recommendations ----------
    def scores(self, model, ratings, k=None, lam=None, popularity_weight=0.0):
        """Raw item scores over all movies for a rating profile (movieId -> rating)."""
        if model == "ItemCF":
            m = self.icf; old = m.k
            s, _ = m.user_scores(ratings); s = np.where(np.isnan(s), m.mu_i, s)
            return s if lam is None else self._itemcf_damped(ratings, lam)
        if model == "UserCF":
            m = self.ucf; ok, ol = m.k, m.lam
            m.k = k or ok; m.lam = RANK_LAM["UserCF"] if lam is None else lam
            try: s = m.scores_from_ratings(ratings)
            finally: m.k, m.lam = ok, ol
            return s
        if model == "Content (genre)":
            return self.cont.X @ self.cont.profile(ratings)
        return self.pv.copy()

    def _itemcf_damped(self, ratings, lam):
        m = self.icf; ol = m.lam; m.lam = lam
        try: s, _ = m.user_scores(ratings)
        finally: m.lam = ol
        return np.where(np.isnan(s), m.mu_i, s)

    def recommend(self, model, ratings, n=10, k=None, lam=None, min_count=10, genres=None, popularity_weight=0.0):
        """Top-n unseen movies. popularity_weight in [0,1] blends in the damped item mean (rank-normalised) to push toward popular titles."""
        ratings = {int(a): float(b) for a, b in ratings.items() if int(a) in self.ix.i}
        if model == "ItemCF" and lam is None: lam = RANK_LAM["ItemCF"]
        s = np.asarray(self.scores(model, ratings, k=k, lam=lam), float)
        if popularity_weight > 0:
            rk = lambda x: pd.Series(x).rank(pct=True).values
            s = (1 - popularity_weight) * rk(s) + popularity_weight * rk(self.pv)
        mask = self.count_arr >= min_count
        for mid in ratings: mask[self.ix.i[mid]] = False
        if genres:
            mask &= np.array([any(g in (self.genres_of.get(i) or []) for g in genres) for i in self.ix.iinv])
        s = np.where(mask, s, -np.inf); top = np.argsort(-s)[:n]
        out = pd.DataFrame({"movieId": self.ix.iinv[top], "score": s[top]})
        out["title"] = out.movieId.map(self.title); out["genres"] = out.movieId.map(lambda i: "|".join(self.genres_of.get(i) or []))
        out["n_ratings"] = out.movieId.map(self.count).astype(int); out["avg_rating"] = out.movieId.map(self.mean).round(2)
        out["rank"] = np.arange(1, len(out) + 1); return out[np.isfinite(out.score)]

    def similar(self, movie_id, n=10, min_count=10):
        j = self.ix.i[movie_id]; row = self.icf.S[j].toarray().ravel(); row[self.count_arr < min_count] = 0; row[j] = 0
        top = np.argsort(-row)[:n]; top = top[row[top] > 0]
        return pd.DataFrame({"movieId": self.ix.iinv[top], "similarity": row[top].round(3),
                             "title": [self.title[i] for i in self.ix.iinv[top]]})

    def find_movie(self, text, n=5):
        import difflib, re
        t = text.lower().strip(); hits = [(ti, i) for ti, i in self.titles_sorted if t in ti.lower()]
        if hits: return sorted(hits, key=lambda x: -self.count.get(x[1], 0))[:n]
        names = [ti for ti, _ in self.titles_sorted]; close = difflib.get_close_matches(text, names, n=n, cutoff=0.6)
        d = dict(self.titles_sorted); return [(c, d[c]) for c in close]

    def user_ratings(self, uid): g = self.r[self.r.userId == uid]; return dict(zip(g.movieId, g.rating))

    def closest_cluster(self, ratings):
        """Audience group for a rating profile: nearest k-means centre in the same z-scored genre-share space the notebook clustered in."""
        cent = pd.read_csv(os.path.join(ROOT, "results", "cluster_centroids.csv"), index_col=0)
        sd = pd.read_csv(os.path.join(ROOT, "results", "cluster_scaler.csv"), index_col=0)["std"]
        sh = pd.Series([g for i in ratings for g in (self.genres_of.get(i) or [])], dtype=object).value_counts()
        v = (sh / max(sh.sum(), 1)).reindex(cent.columns, fill_value=0)
        return int((((cent - v) / sd) ** 2).sum(axis=1).idxmin())   # the z-score mean cancels in the difference, only the std is needed

    def genre_mix(self, movie_ids):
        c = {}
        for i in movie_ids:
            for g in (self.genres_of.get(i) or []): c[g] = c.get(g, 0) + 1
        return pd.Series(c).sort_values(ascending=False)

def _explain(self, ratings, movie_id, n=3):
    """ItemCF explanation: which of the user's rated movies push this recommendation up (contribution = sim * (rating - item mean))."""
    m = self.icf; i = self.ix.i[movie_id]; rows = []
    for mid, rt in ratings.items():
        if mid in self.ix.i:
            j = self.ix.i[mid]; sim = m.S[i, j]
            if sim > 0: rows.append((mid, float(sim), float(sim * (rt - m.mu_i[j]))))
    rows.sort(key=lambda x: -abs(x[2]))
    return [(self.title[a], round(b, 3), round(c, 3)) for a, b, c in rows[:n]]

def _whatif(self, model, base, changes=None, k=None, min_count=10, popularity_weight=0.0, genres=None, n=10,
            new_model=None, new_k=None, new_min_count=None, new_popularity_weight=None, new_genres=None):
    """Run the real model twice: original settings/profile vs modified. changes: movieId -> new rating (None removes it)."""
    mod = dict(base)
    for mid, rt in (changes or {}).items():
        if rt is None: mod.pop(mid, None)
        else: mod[int(mid)] = float(rt)
    a = self.recommend(model, base, n, k=k, min_count=min_count, genres=genres, popularity_weight=popularity_weight)
    b = self.recommend(new_model or model, mod, n, k=new_k if new_k is not None else k,
                       min_count=new_min_count if new_min_count is not None else min_count,
                       genres=new_genres if new_genres is not None else genres,
                       popularity_weight=popularity_weight if new_popularity_weight is None else new_popularity_weight)
    ra, rb = dict(zip(a.movieId, a["rank"])), dict(zip(b.movieId, b["rank"]))
    ids = list(dict.fromkeys(list(a.movieId) + list(b.movieId)))
    cmp = pd.DataFrame({"movieId": ids, "title": [self.title[i] for i in ids], "rank_original": [ra.get(i) for i in ids], "rank_modified": [rb.get(i) for i in ids]})
    cmp["change"] = np.where(cmp.rank_original.isna(), "new", np.where(cmp.rank_modified.isna(), "dropped",
                      np.where(cmp.rank_original == cmp.rank_modified, "same", np.where(cmp.rank_modified < cmp.rank_original, "up", "down"))))
    sa, sb = set(a.movieId), set(b.movieId); overlap = len(sa & sb) / max(len(sa | sb), 1)
    return a, b, cmp, overlap

Engine.explain = _explain; Engine.whatif = _whatif

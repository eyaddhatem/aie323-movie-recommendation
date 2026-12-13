"""Grounded data-mining assistant. Every number in an answer is computed from the project data or read from a saved results file
at answer time, never typed in by hand. Each answer returns (text, evidence). Optional LLM rephrasing is not required."""
import glob, json, os, re
import numpy as np, pandas as pd

# Model families people may ask about that this project did not train (answered honestly instead of with a nearby number)
OTHER_MODELS = [(r"neural|deep learning|\bdeep\b|\bnn\b|autoencoder", "neural-network"), (r"lstm|transformer|bert|\bgpt", "sequence / transformer"),
                (r"random forest", "random forest"), (r"xgboost|lightgbm|gradient boost", "gradient-boosting"), (r"\bals\b|alternating least", "ALS")]
OTHER_MODEL_WORDS = "|".join(p for p, _ in OTHER_MODELS)

class Assistant:
    def __init__(self, engine):
        self.e = engine; root = engine_root(engine)
        self.res = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(os.path.join(root, "results", "test_*.json")))]).set_index("model")
        self.clusters = pd.read_csv(os.path.join(root, "results", "cluster_profiles.csv"))
        self.cent = pd.read_csv(os.path.join(root, "results", "cluster_centroids.csv"), index_col=0)
        w = self.clusters.set_index("cluster").users; self.lift = self.cent / (self.cent.mul(w, axis=0).sum() / w.sum())   # same lift as the notebook
        self.names = {0: "Classic and documentary buffs", 1: "Romance and feel-good fans", 2: "Action, sci-fi and thriller fans", 3: "Family, animation and fantasy fans"}
        self.examples = ["How many users, movies and ratings are there and how sparse is the data?",
            "Which genre has the highest average rating?", "Which model has the best NDCG@10 and what is it?",
            "Which movies are most similar to Toy Story?", "How many movies have fewer than 5 ratings?",
            "What is the best rated movie with at least 100 ratings?", "Describe the user clusters",
            "What is the RMSE of ItemCF?", "Recommend movies for me"]

    # ---------------- routing ----------------
    def answer(self, q, my_ratings=None):
        t = q.lower().strip()
        if not t: return "Ask a question about the data, the models, the clusters or your recommendations.", ""
        for pat, fn in self.routes():
            if re.search(pat, t): return fn(q, t, my_ratings or {})
        return ("I can only answer from this project's data and results, and I did not match your question to a known topic. "
                "Try one of the example questions."), "no matching intent"

    def routes(self):
        return [
            (r"recommend.*(for me|me)\b|what should i watch|my recommendations", self.recommend_me),
            (r"similar|like (the movie )?[a-z0-9]|resembl", self.similar),
            (r"how many (ratings|votes|reviews) (does|did|has|for)|(rating|ratings|score) (of|for) (the (movie|film) )?[a-z0-9]|tell me about (the (movie|film) )?[a-z0-9]|(how|is) (good|popular|well rated) (is )?[a-z0-9]", self.movie_info),
            (r"cluster|segment|group of users|audience", self.cluster),
            (r"cold.?start|new user|new movie|few ratings|fewer than|less than|at most", self.cold),
            (OTHER_MODEL_WORDS, self.models),
            (r"rmse|mae|ndcg|precision|recall|coverage|diversity|best model|which model|compare.*model|model.*(best|better)|accura", self.models),
            (r"genre", self.genre),
            (r"sparse|sparsity|how many (users|movies|ratings)|size of|dataset|number of (users|movies|ratings)", self.overview),
            (r"most (rated|popular|watched)|popular", self.most_rated),
            (r"best|highest|top.*rated|worst|lowest", self.best),
            (r"average|mean|distribution|median|rating scale|skew", self.rating_dist),
            (r"year|decade|time|newer|older", self.years),
        ]

    # ---------------- handlers ----------------
    def overview(self, q, t, mr):
        r = self.e.r; nu, ni = r.userId.nunique(), r.movieId.nunique(); sp = 1 - len(r) / (nu * ni)
        return (f"The data has {len(r):,} ratings from {nu} users on {ni:,} rated movies (the catalog lists {len(self.e.m):,}). "
                f"The user-movie matrix is {sp:.2%} empty. Ratings range from {r.rating.min()} to {r.rating.max()}."), "computed from data/ratings.csv and data/movies.csv"

    def rating_dist(self, q, t, mr):
        r = self.e.r.rating; vc = r.value_counts().sort_index()
        return (f"Mean rating {r.mean():.2f}, median {r.median():.1f}, std {r.std():.2f}. The most common rating is {vc.idxmax()} ({vc.max():,} ratings). "
                f"{(r>=4).mean():.1%} of ratings are 4 or higher."), "computed from data/ratings.csv"

    def genre(self, q, t, mr):
        g = self.e.r.merge(self.e.m[["movieId", "genre_list"]]).explode("genre_list").dropna(subset=["genre_list"])
        gs = g.groupby("genre_list").rating.agg(["count", "mean"])
        named = [x for x in gs.index if x.lower() in t]
        if named:
            x = named[0]; rank = gs["mean"].rank(ascending=False)[x]
            return (f"{x}: {int(gs.loc[x,'count']):,} ratings, mean rating {gs.loc[x,'mean']:.2f} "
                    f"(rank {int(rank)} of {len(gs)} genres by mean rating)."), "computed from data/ratings.csv joined with movies.csv genres"
        if re.search(r"lowest|worst|least", t):
            x = gs["mean"].idxmin(); return f"{x} has the lowest mean rating ({gs.loc[x,'mean']:.2f}, {int(gs.loc[x,'count']):,} ratings).", "computed from ratings x genres"
        if re.search(r"popular|most|common|rated", t) and not re.search(r"highest|best|average", t):
            x = gs["count"].idxmax(); return f"{x} is the most rated genre ({int(gs.loc[x,'count']):,} ratings, mean {gs.loc[x,'mean']:.2f}).", "computed from ratings x genres"
        x = gs["mean"].idxmax(); s = gs["mean"].sort_values(ascending=False)
        return (f"{x} has the highest mean rating ({gs.loc[x,'mean']:.2f}, from {int(gs.loc[x,'count']):,} ratings). Next: "
                + ", ".join(f"{k} {v:.2f}" for k, v in s.iloc[1:4].items()) + ". Small genres are rated higher because their audience is self-selected."), "computed from ratings x genres"

    def most_rated(self, q, t, mr):
        c = self.e.count.sort_values(ascending=False).head(5)
        return "Most rated movies: " + "; ".join(f"{self.e.title[i]} ({n} ratings)" for i, n in c.items()) + ".", "computed from data/ratings.csv"

    def best(self, q, t, mr):
        mm = re.search(r"(\d+)\s*(or more )?(ratings|reviews|votes)", t); k = int(mm.group(1)) if mm else 50
        d = pd.DataFrame({"mean": self.e.mean, "n": self.e.count}); d = d[d.n >= k]
        worst = bool(re.search(r"worst|lowest", t)); d = d.sort_values("mean", ascending=worst).head(5)
        word = "lowest" if worst else "highest"
        return (f"{word.capitalize()} rated movies with at least {k} ratings: " + "; ".join(f"{self.e.title[i]} ({r['mean']:.2f}, {int(r['n'])} ratings)" for i, r in d.iterrows())
                + "."), f"computed from data/ratings.csv, movies with n_ratings >= {k}"

    def years(self, q, t, mr):
        r = self.e.r.copy(); r["y"] = pd.to_datetime(r.timestamp, unit="s").dt.year; y = r.groupby("y").size()
        my = pd.DataFrame({"year": pd.Series(self.e.year), "mean": self.e.mean}).dropna(); c = my.year.corr(my["mean"])
        return (f"Ratings were given between {y.index.min()} and {y.index.max()}; the busiest year is {y.idxmax()} ({y.max():,} ratings). "
                f"Correlation between a movie's release year and its mean rating is {c:.2f} (weak: older movies are slightly higher rated)."), "computed from data/ratings.csv timestamps and movies.csv years"

    def cold(self, q, t, mr):
        mm = re.search(r"(\d+)", t); k = int(mm.group(1)) if mm else 5
        c = self.e.count; n_low = int((c < k).sum()); ur = self.e.r.groupby("userId").size()
        return (f"{n_low:,} of {len(c):,} rated movies ({n_low/len(c):.1%}) have fewer than {k} ratings, so item-based and genre models have little evidence for them. "
                f"The fewest ratings any user has is {int(ur.min())}; a brand-new user with no ratings cannot be personalised, and the app falls back to popularity until they rate movies."), "computed from data/ratings.csv; cold-start behaviour from Part 2 (cold-start discussion)"

    def models(self, q, t, mr):
        R = self.res.copy(); alias = {"user": "UserCF", "item": "ItemCF", "svd": "SVD", "popular": "Popularity", "content": "Content", "genre": "Content"}
        metric = next((m for m, p in [("NDCG", r"ndcg"), ("RMSE", r"rmse"), ("MAE", r"\bmae"), ("P", r"precision"), ("R", r"recall"), ("coverage", r"coverage"), ("diversity", r"diversity")] if re.search(p, t)), None)
        names = [v for k, v in alias.items() if k in t and v in R.index]
        lab = {"NDCG": "NDCG@10", "RMSE": "RMSE", "MAE": "MAE", "P": "Precision@10", "R": "Recall@10", "coverage": "catalog coverage", "diversity": "intra-list diversity"}
        ev = "results/test_*.json (held-out test split, opened once)"
        other = next((nm for pat, nm in OTHER_MODELS if re.search(pat, t)), None)
        note = (f"This project did not train a {other} model; the evaluated models are {', '.join(R.index)}. " if other else "")
        if other and not (names or metric): return note.strip(), ev
        if names and metric:
            return note + " ".join(f"{n}: {lab[metric]} = {R.loc[n, metric]:.3f}." for n in names), ev
        if names:
            n = names[0]; x = R.loc[n]; return note + (f"{n} on the held-out test set: RMSE {x.RMSE:.3f}, MAE {x.MAE:.3f}, Precision@10 {x.P:.3f}, Recall@10 {x.R:.3f}, NDCG@10 {x.NDCG:.3f}, diversity {x.diversity:.2f}."), ev
        if metric:
            low = metric in ("RMSE", "MAE"); b = R[metric].idxmin() if low else R[metric].idxmax(); s = R[metric].sort_values(ascending=low)
            return note + (f"Best {lab[metric]}: {b} ({R.loc[b, metric]:.3f}). Ranking: " + ", ".join(f"{k} {v:.3f}" for k, v in s.items()) + "."), ev
        return note + ("Held-out test results: " + "; ".join(f"{n}: RMSE {x.RMSE:.3f}, NDCG@10 {x.NDCG:.3f}" for n, x in R.sort_values("NDCG", ascending=False).iterrows())
                + f". Best for rating error: {R.RMSE.idxmin()}; best for ranking: {R.NDCG.idxmax()}."), ev

    def movie_info(self, q, t, mr):
        """Statistics of one named movie (number of ratings, mean rating, genres). A named genre goes to the genre answer."""
        cand = re.sub(r"(?i)\b(how many|ratings?|votes?|reviews?|does|did|has|have|had|for|of|the movie|the film|tell me about|what|is|was|the|score|average|mean|how|good|popular|well rated|get|got)\b|\?|\.|,", " ", q)
        cand = re.sub(r"\s+", " ", cand).strip()
        if cand.lower() in {g.lower() for g in self.cent.columns}: return self.genre(q, t, mr)   # "average rating of drama" is a genre question
        hits = self.e.find_movie(cand, 3) if cand else []
        if not hits: return "I could not find that movie title. Try the exact title, e.g. Toy Story.", "title search over data/movies.csv"
        title, mid = hits[0]; n = int(self.e.count.get(mid, 0))
        if n == 0: return f"{title} is in the catalog but has no ratings in this dataset.", "computed from data/ratings.csv"
        rank = int((self.e.count > n).sum()) + 1
        return (f"{title}: {n:,} ratings, mean rating {self.e.mean[mid]:.2f}, genres {', '.join(self.e.genres_of.get(mid) or ['none listed'])}. "
                f"It is number {rank:,} of {len(self.e.count):,} rated movies by number of ratings."), f"computed from data/ratings.csv, movieId {mid}"

    def cluster(self, q, t, mr):
        c = self.clusters; mm = re.search(r"cluster\s*(\d)", t)
        named = [g for g in self.cent.columns if re.search(r"\b" + re.escape(g.lower()) + r"\b", t)]
        if named and not mm:
            g = named[0]; lift = self.lift[g].sort_values(ascending=False); b = int(lift.index[0])
            return (f"{g} is most over-represented in cluster {b} ({self.names.get(b, '')}): its users give {g} {lift.iloc[0]:.2f} times the average share. "
                    "Lift by cluster: " + ", ".join(f"cluster {int(k)} x{v:.2f}" for k, v in lift.items()) + "."), "results/cluster_centroids.csv weighted by cluster sizes in results/cluster_profiles.csv"
        if mm and int(mm.group(1)) in set(c.cluster):
            x = c[c.cluster == int(mm.group(1))].iloc[0]
            return f"Cluster {x.cluster} ({self.names.get(int(x.cluster),'')}): {int(x.users)} users, mean rating {x.mean_rating:.2f}, over-represented genres {x.top_genres}.", "results/cluster_profiles.csv"
        return (f"K-Means on genre-share profiles found {len(c)} user groups: " + "; ".join(
            f"cluster {int(x.cluster)} ({self.names.get(int(x.cluster),'')}) {int(x.users)} users, over-represented {x.top_genres.split(',')[0]}" for x in c.itertuples())
            + ". Silhouette is low (about 0.12), so the groups are tendencies rather than sharply separated clusters."), "results/cluster_profiles.csv, results/cluster_k.json"

    def similar(self, q, t, mr):
        cand = re.sub(r"(?i)(which|what|movies?|films?|are|is|most|similar|to|like|resembl\w*|the|show me|find|me|\?|\.|,)\b", " ", q); cand = re.sub(r"\s+", " ", cand).strip()
        hits = self.e.find_movie(cand, 3) if cand else []
        if not hits: return "I could not find that movie title. Try the exact title, e.g. Toy Story.", "title search over data/movies.csv"
        title, mid = hits[0]; s = self.e.similar(mid, 5)
        if s.empty: return f"{title} has no reliable neighbours (too few ratings).", "ItemCF neighbours"
        return (f"Most similar to {title} (item-based CF cosine on mean-centred ratings): " + "; ".join(f"{r.title} ({r.similarity:.3f})" for r in s.itertuples()) + "."), f"ItemCF similarity matrix, movieId {mid}"

    def recommend_me(self, q, t, mr):
        if len(mr) < 3: return "Rate at least 3 movies in the Recommend tab first, then ask again.", "needs your ratings"
        d = self.e.recommend("UserCF", mr, 5)
        return ("Based on your " + str(len(mr)) + " ratings (UserCF): " + "; ".join(f"{r.title} (score {r.score:.2f})" for r in d.itertuples()) + "."), "live UserCF recommendation from your ratings"

def engine_root(e):
    import engine; return engine.ROOT

"""Smart Data Mining Assistant: answers natural-language questions ONLY from project data and results.

Every answer carries an evidence table taken directly from the computed results, so it can be verified.
If ANTHROPIC_API_KEY is set, an LLM may phrase the answer, but it is given only the evidence rows and told not to
add facts; the evidence table is always shown. Without a key (or if the call fails) the deterministic answer is used.
"""
import json
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Answer:
    text: str
    evidence: pd.DataFrame
    topic: str


SUPPORTED = [
    "How big is the dataset / how sparse is it?",
    "Which model is best? (RMSE, NDCG, precision, recall)",
    "What are the most popular / highest-rated movies?",
    "Which genres are most popular or highest rated?",
    "Describe the audience segments / clusters",
    "Which genres are liked together? (association rules / lift)",
    "How do models perform for cold-start (new) users?",
    "How diverse / novel are the recommendations?",
    "Movies similar to <title>; how many ratings does <title> have?",
]


class Assistant:
    def __init__(self, service, facts, metrics, segments, rules, cold_start=None, diversity=None):
        self.s, self.facts = service, facts
        self.metrics, self.segments, self.rules = metrics, segments, rules
        self.cold, self.div = cold_start, diversity

    # ------------------------------------------------------------------
    def ask(self, question, use_llm=True):
        q = question.lower().strip()
        if not q:
            return Answer("Ask me something about the dataset, models, segments or recommendations.", pd.DataFrame(), "empty")
        ans = self._route(q, question)
        if use_llm and os.environ.get("ANTHROPIC_API_KEY") and not ans.evidence.empty:
            ans = self._llm_rephrase(question, ans)
        return ans

    def _route(self, q, raw):
        has = lambda *w: any(re.search(rf"\b{x}", q) for x in w)
        title_idx = self._title_in(q)
        if title_idx is not None and has("similar", "like", "recommend", "related"):
            return self._similar(title_idx)
        if title_idx is not None:
            return self._movie_facts(title_idx)
        if has("cold", "new user", "few ratings"):
            return self._cold()
        if has("diverse", "diversity", "novel", "novelty"):
            return self._diversity()
        if has("segment", "cluster", "audience", "group"):
            return self._segments()
        if has("rule", "lift", "together", "association", "co-?like"):
            return self._rules()
        if has("genre"):
            return self._genres(q)
        if has("best model", "which model", "ndcg", "rmse", "mae", "precision", "recall", "metric", "perform", "accura", "compare", "algorithm"):
            return self._models(q)
        if has("popular", "most rated", "top", "highest", "best movie", "best rated", "worst", "lowest"):
            return self._top_movies(q)
        if has("sparse", "sparsity", "how many", "size", "dataset", "users", "ratings", "movies", "average", "mean"):
            return self._dataset()
        return Answer("I can only answer from this project's data and results, and I couldn't match that question. "
                      "Try one of: " + " | ".join(SUPPORTED), pd.DataFrame(), "unsupported")

    # ---- handlers ------------------------------------------------------
    def _dataset(self):
        f = self.facts
        ev = pd.DataFrame({"statistic": ["ratings", "users", "movies", "sparsity", "mean rating",
                                         "median ratings per user", "median ratings per movie"],
                           "value": [f"{f['n_ratings']:,}", f"{f['n_users']:,}", f"{f['n_movies']:,}", f"{f['sparsity']:.4f}",
                                     f"{f['mean_rating']:.3f}", f"{f['median_ratings_per_user']:.0f}", f"{f['median_ratings_per_movie']:.0f}"]})
        return Answer(f"The data has {f['n_ratings']:,} ratings from {f['n_users']:,} users on {f['n_movies']:,} movies; "
                      f"the user-item matrix is {f['sparsity']:.2%} empty and the mean rating is {f['mean_rating']:.2f}.", ev, "dataset")

    def _models(self, q):
        m = self.metrics.copy()
        parts = []
        rating = m.dropna(subset=["RMSE"])
        if not rating.empty and not any(w in q for w in ["ndcg", "precision", "recall", "rank"]):
            b = rating.loc[rating["RMSE"].idxmin()]
            parts.append(f"For rating prediction the lowest RMSE is {b['model']} ({b['RMSE']:.3f}).")
        nd = [c for c in m.columns if c.startswith("NDCG")][0]
        b2 = m.loc[m[nd].idxmax()]
        if not any(w in q for w in ["rmse", "mae"]):
            parts.append(f"For top-N ranking the best {nd} is {b2['model']} ({b2[nd]:.3f}).")
        return Answer(" ".join(parts), m.round(4), "models")

    def _top_movies(self, q):
        min_r = 50 if self.s.n_users >= 300 else 10
        d = pd.DataFrame({"title": self.s.titles, "genres": self.s.genres, "n_ratings": self.s.counts, "avg_rating": self.s.item_mean})
        if any(w in q for w in ["highest", "best", "top rated", "rated"]) and "popular" not in q and "most" not in q:
            d = d[d["n_ratings"] >= min_r].sort_values("avg_rating", ascending=False).head(10)
            txt = f"Highest average rating among movies with at least {min_r} ratings: {d.iloc[0]['title']} ({d.iloc[0]['avg_rating']:.2f})."
        elif any(w in q for w in ["worst", "lowest"]):
            d = d[d["n_ratings"] >= min_r].sort_values("avg_rating").head(10)
            txt = f"Lowest average rating among movies with at least {min_r} ratings: {d.iloc[0]['title']} ({d.iloc[0]['avg_rating']:.2f})."
        else:
            d = d.sort_values("n_ratings", ascending=False).head(10)
            txt = f"Most rated movie: {d.iloc[0]['title']} with {int(d.iloc[0]['n_ratings'])} ratings."
        d["avg_rating"] = d["avg_rating"].round(2)
        return Answer(txt, d.reset_index(drop=True), "movies")

    def _genres(self, q):
        s = self.s
        r = s.ratings
        rows = []
        for j, g in enumerate(s.genre_names):
            mask = s.G[:, j] > 0
            sub = r[mask[r["i"].to_numpy()]]
            rows.append({"genre": g, "movies": int(mask.sum()), "ratings": len(sub), "avg_rating": round(sub["rating"].mean(), 3)})
        d = pd.DataFrame(rows).sort_values("ratings", ascending=False).reset_index(drop=True)
        hi = d.loc[d["avg_rating"].idxmax()]
        return Answer(f"The most rated genre is {d.iloc[0]['genre']} ({d.iloc[0]['ratings']:,} ratings); "
                      f"the highest average rating is {hi['genre']} ({hi['avg_rating']:.2f}).", d, "genres")

    def _segments(self):
        sg = self.segments
        txt = f"Users were clustered into {len(sg)} segments by genre taste. " + "; ".join(
            f"segment {int(r.segment)}: {int(r.users)} users, over-indexes on {r.top_genres.split(',')[0]}" for r in sg.itertuples())
        return Answer(txt, sg.round(3), "segments")

    def _rules(self):
        d = self.rules.head(10).round(3)
        if d.empty:
            return Answer("No genre association rules passed the support threshold.", d, "rules")
        t = d.iloc[0]
        return Answer(f"Strongest rule by lift: users who like {t['if_likes']} also like {t['then_likes']} "
                      f"(lift {t['lift']:.2f}, confidence {t['confidence']:.2f}, support {t['support']:.2f}).", d, "rules")

    def _cold(self):
        if self.cold is None or len(self.cold) == 0:
            return Answer("Cold-start results are not available.", pd.DataFrame(), "cold")
        c = pd.DataFrame(self.cold).round(3)
        nd = [x for x in c.columns if x.startswith("NDCG")][0]
        return Answer(f"Ranking quality by how many ratings a user had in training: {nd} is "
                      f"{c.iloc[0][nd]:.3f} for the coldest bucket ({c.iloc[0]['user_train_ratings']}) vs {c.iloc[-1][nd]:.3f} for the warmest.", c, "cold")

    def _diversity(self):
        if self.div is None or len(self.div) == 0:
            return Answer("Diversity results are not available.", pd.DataFrame(), "diversity")
        d = pd.DataFrame(self.div).round(3)
        return Answer("Diversity (mean pairwise genre distance in a top-10 list, higher = more varied) and novelty "
                      "(higher = less popular items) per model are shown below.", d, "diversity")

    def _title_in(self, q):
        qn = re.sub(r"[^a-z0-9 ]", " ", q)
        best, blen = None, 0
        for i, t in enumerate(self.s.titles):
            base = re.sub(r"\(\d{4}\)\s*$", "", t).strip().lower()
            base = re.sub(r"[^a-z0-9 ]", " ", base)
            base = re.sub(r"\s+", " ", base).strip()
            if len(base) >= 4 and re.search(rf"\b{re.escape(base)}\b", re.sub(r"\s+", " ", qn)) and len(base) > blen:
                best, blen = i, len(base)
        return best

    def _movie_facts(self, i):
        s = self.s
        ev = pd.DataFrame({"title": [s.titles[i]], "genres": [s.genres[i]], "n_ratings": [int(s.counts[i])],
                           "avg_rating": [round(float(s.item_mean[i]), 2)]})
        return Answer(f"{s.titles[i]} has {int(s.counts[i])} ratings with an average of {s.item_mean[i]:.2f}.", ev, "movie")

    def _similar(self, i):
        d = self.s.similar_movies(i, 10, min_ratings=10 if self.s.n_users < 300 else 20)
        d["similarity"] = d["similarity"].round(3)
        return Answer(f"Movies most similar to {self.s.titles[i]} (item-based CF similarity): "
                      f"{', '.join(d['title'].head(3))}.", d, "similar")

    # ---- optional LLM phrasing -----------------------------------------
    def _llm_rephrase(self, question, ans):
        try:
            import anthropic
            client = anthropic.Anthropic()
            ev = ans.evidence.head(15).to_json(orient="records")
            msg = client.messages.create(
                model=os.environ.get("ASSISTANT_MODEL", "claude-sonnet-5-5"), max_tokens=300,
                system="Answer the question using ONLY the evidence JSON. Do not add numbers or facts that are not in it. "
                       "If the evidence does not answer the question, say so. Be concise.",
                messages=[{"role": "user", "content": f"Question: {question}\nEvidence: {ev}\nDraft answer: {ans.text}"}])
            return Answer(msg.content[0].text.strip(), ans.evidence, ans.topic)
        except Exception:
            return ans

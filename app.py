"""Streamlit app: movie recommendations, what-if simulator, audience segments, model results, data assistant.

Run:  streamlit run app.py        (set MOVIELENS_DIR to the folder holding ratings.csv / movies.csv)
"""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import run as pipeline
from moviereco.assistant import SUPPORTED, Assistant
from moviereco.data import load_movielens, make_synthetic
from moviereco.service import METHODS, MovieService

DATA_DIR = Path(os.environ.get("MOVIELENS_DIR", "data/ml-latest-small"))
RESULTS = Path(os.environ.get("RESULTS_DIR", "results"))

st.set_page_config(page_title="Movie Recommender & Audience Mining", layout="wide")


@st.cache_resource(show_spinner="Loading data and training models...")
def load_world():
    synthetic = not (DATA_DIR / "ratings.csv").exists() and not (DATA_DIR / "ratings.dat").exists()
    if synthetic:
        ratings, movies = make_synthetic()
    else:
        ratings, movies = load_movielens(DATA_DIR)
    out = RESULTS if not synthetic else Path("results_synthetic")
    if not (out / "facts.json").exists():
        pipeline.main(["--synthetic", "--out", str(out)] if synthetic else ["--data-dir", str(DATA_DIR), "--out", str(out)])
    svc = MovieService(ratings, movies)
    facts = json.load(open(out / "facts.json"))
    metrics = pd.read_csv(out / "model_metrics.csv")
    segs = pd.read_csv(out / "audience_segments.csv")
    rules = pd.read_csv(out / "genre_rules.csv")
    cold = pd.read_csv(out / "cold_start.csv")
    div = pd.read_csv(out / "diversity_novelty.csv")
    cold_b = cold[cold["model"] == "ItemKNN"].drop(columns="model").to_dict("records")
    asst = Assistant(svc, facts, metrics, segs, rules, cold_start=cold_b, diversity=div.to_dict("records"))
    return svc, facts, metrics, segs, rules, cold, div, asst, out, synthetic


svc, facts, metrics, segs, rules, cold, div, asst, out_dir, synthetic = load_world()

st.title("Movie Recommendation & Audience Mining")
if synthetic:
    st.warning("Demo mode: MovieLens files not found, using generated data. Set MOVIELENS_DIR to use the real dataset.")
st.caption(f"{facts['n_ratings']:,} ratings | {facts['n_users']:,} users | {facts['n_movies']:,} movies")

tab_rec, tab_whatif, tab_aud, tab_models, tab_ask = st.tabs(
    ["Recommend", "What-if simulator", "Audience segments", "Model results & EDA", "Ask the data"])

if "profile" not in st.session_state:
    st.session_state.profile = pd.DataFrame({"title": [], "rating": []})

popular = sorted(range(svc.n_items), key=lambda i: -svc.counts[i])
title_options = [svc.titles[i] for i in popular]

# ------------------------------------------------------------------ Recommend
with tab_rec:
    st.subheader("1. Tell us what you've watched")
    chosen = st.multiselect("Search and pick movies (most-rated first)", title_options,
                            default=[t for t in st.session_state.profile["title"] if t in title_options])
    prev = dict(zip(st.session_state.profile["title"], st.session_state.profile["rating"]))
    table = pd.DataFrame({"title": chosen, "rating": [prev.get(t, 4.5) for t in chosen]})
    edited = st.data_editor(table, hide_index=True, width="stretch", disabled=["title"],
                            column_config={"rating": st.column_config.NumberColumn("your rating", min_value=0.5, max_value=5.0, step=0.5)})
    st.session_state.profile = edited
    c1, c2, c3, c4 = st.columns(4)
    method = c1.selectbox("Method", METHODS)
    n = c2.slider("How many", 5, 30, 10)
    min_r = c3.slider("Min. ratings per movie", 0, 200, 20 if svc.n_users > 300 else 5)
    genres = c4.multiselect("Only genres", svc.genre_names)
    if st.button("Recommend", type="primary"):
        st.session_state.run_rec = True
    if st.session_state.get("run_rec"):
        try:
            rated = {r.title: float(r.rating) for r in edited.itertuples() if pd.notna(r.rating)}
            recs = svc.recommend(rated, method, n, genres or None, min_r)
            if recs.empty:
                st.info("No movies match those filters. Lower the minimum ratings or remove the genre filter.")
            else:
                st.dataframe(recs[["rank", "title", "genres", "avg_rating", "n_ratings", "why"]], hide_index=True, width="stretch")
                st.plotly_chart(px.bar(recs.iloc[::-1], x="score", y="title", orientation="h", title=f"Recommendation scores ({method})"),
                                width="stretch")
        except ValueError as e:
            st.error(str(e))
    st.caption("Item-based CF explains each pick by your most similar rated movie. Cold-start: a new user only needs a few ratings "
               "because recommendations are computed from the movies you enter, not from a stored account.")

# ------------------------------------------------------------------ What-if
with tab_whatif:
    st.subheader("What-if simulator")
    st.write("Change your ratings or the algorithm settings and see how the recommendations move. "
             "This shows how the model responds to inputs; it does not prove what you would actually enjoy.")
    base = st.session_state.profile
    if len(base) == 0:
        st.info("Pick and rate some movies in the Recommend tab first.")
    else:
        a, b = st.columns(2)
        with a:
            st.markdown("**Original scenario**")
            mA = st.selectbox("Method", METHODS, key="mA")
            wA = st.slider("Genre-content blend", 0.0, 1.0, 0.0, 0.1, key="wA")
        with b:
            st.markdown("**Modified scenario**")
            mB = st.selectbox("Method", METHODS, key="mB", index=min(2, len(METHODS) - 1))
            wB = st.slider("Genre-content blend", 0.0, 1.0, 0.0, 0.1, key="wB")
            min_rB = st.slider("Min. ratings per movie", 0, 200, 20 if svc.n_users > 300 else 5, key="mrB")
        st.markdown("**Edit ratings for the modified scenario** (set a rating to 0 to remove that movie)")
        mod_tbl = st.data_editor(base.assign(rating=base["rating"].astype(float)), hide_index=True, key="modtbl", disabled=["title"],
                                 width="stretch",
                                 column_config={"rating": st.column_config.NumberColumn(min_value=0.0, max_value=5.0, step=0.5)})
        try:
            rated_A = {r.title: float(r.rating) for r in base.itertuples()}
            rated_B = {r.title: float(r.rating) for r in mod_tbl.itertuples() if float(r.rating) > 0}
            min_rA = 20 if svc.n_users > 300 else 5
            A = svc.recommend(rated_A, mA, 10, None, min_rA, wA)
            B = svc.recommend(rated_B, mB, 10, None, min_rB, wB)
            cmp_df, overlap = svc.compare(A, B)
            st.metric("Top-10 overlap between scenarios", f"{overlap:.0%}")
            cmp_show = cmp_df.copy()
            cmp_show["rank_modified"] = cmp_show["rank_modified"].fillna(11)
            cmp_show["rank_original"] = cmp_show["rank_original"].fillna(11)
            long = cmp_show.melt(id_vars="title", value_vars=["rank_original", "rank_modified"], var_name="scenario", value_name="rank")
            st.plotly_chart(px.line(long, x="scenario", y="rank", color="title", markers=True,
                                    title="Rank movement (11 = not in top 10)").update_yaxes(autorange="reversed"), width="stretch")
            st.dataframe(cmp_df, hide_index=True, width="stretch")
        except ValueError as e:
            st.error(str(e))

# ------------------------------------------------------------------ Audience
with tab_aud:
    st.subheader(f"Audience segments (K-Means, k={facts['best_k_segments']} chosen by silhouette)")
    st.dataframe(segs, hide_index=True, width="stretch")
    st.image(str(out_dir / "segment_genre_lift.png"))
    st.subheader("Genres liked together")
    st.dataframe(rules.head(20), hide_index=True, width="stretch")

# ------------------------------------------------------------------ Models
with tab_models:
    st.subheader("Held-out evaluation")
    st.dataframe(metrics.round(4), hide_index=True, width="stretch")
    st.image(str(out_dir / "model_comparison.png"))
    st.subheader("Diversity & novelty")
    st.dataframe(div.round(3), hide_index=True, width="stretch")
    st.subheader("Cold-start: quality by number of training ratings per user")
    st.dataframe(cold.round(3), hide_index=True, width="stretch")
    st.subheader("Exploratory analysis")
    for f in sorted((out_dir / "eda").glob("*.png")):
        st.image(str(f))

# ------------------------------------------------------------------ Assistant
with tab_ask:
    st.subheader("Smart Data Mining Assistant")
    st.caption("Answers come only from this project's data and results; the evidence table is shown for every answer.")
    with st.expander("Questions I can answer"):
        st.write("\n".join(f"- {s}" for s in SUPPORTED))
    q = st.chat_input("Ask a question about the data, models or recommendations")
    if q:
        with st.chat_message("user"):
            st.write(q)
        ans = asst.ask(q)
        with st.chat_message("assistant"):
            st.write(ans.text)
            if not ans.evidence.empty:
                st.caption("Evidence")
                st.dataframe(ans.evidence, hide_index=True, width="stretch")

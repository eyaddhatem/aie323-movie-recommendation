import os, sys
import numpy as np, pandas as pd, streamlit as st
_here = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_here, "src"), os.path.join(os.path.dirname(_here), "src")):   # static bundle (src/ next to app.py) or repo (app/ and src/ side by side)
    if os.path.isdir(_p): sys.path.insert(0, _p)
from engine import Engine, MODELS, ROOT
from assistant import Assistant
from gemini_bot import GeminiBot, DEFAULT_MODEL

st.set_page_config(page_title="Movie Recommendation & Audience Mining", page_icon="🎬", layout="wide")

@st.cache_resource(show_spinner="Fitting the models on MovieLens (about 10 seconds)...")
def get():
    e = Engine(); return e, Assistant(e)
E, A = get()
if "ratings" not in st.session_state: st.session_state.ratings = {}
if "chat" not in st.session_state: st.session_state.chat = []
ratings = st.session_state.ratings

st.title("🎬 Movie Recommendation & Audience Mining")
st.caption("AIE323 Data Mining project 5 · MovieLens ml-latest-small (100,836 ratings, 610 users, 9,724 movies). Recommendations are produced live by the trained models, not hard-coded.")

with st.sidebar:
    st.header("Your ratings")
    st.write(f"{len(ratings)} rated")
    for mid, rt in list(ratings.items()):
        c1, c2 = st.columns([5, 1]); c1.write(f"{E.title[mid]}: **{rt}**")
        if c2.button("✕", key=f"rm{mid}"): ratings.pop(mid); st.rerun()
    if ratings and st.button("Clear all"): ratings.clear(); st.rerun()
    st.divider(); st.caption("Example taste profiles are in the Recommend tab.")
    personas = {"Sci-fi fan": {"Matrix, The (1999)": 5, "Star Wars: Episode IV - A New Hope (1977)": 5, "Blade Runner (1982)": 4.5, "Alien (1979)": 4.5, "Terminator, The (1984)": 4.5},
                "Family & animation fan": {"Toy Story (1995)": 5, "Finding Nemo (2003)": 5, "Aladdin (1992)": 4.5, "Lion King, The (1994)": 5, "Shrek (2001)": 4.5},
                "Drama / crime fan": {"Shawshank Redemption, The (1994)": 5, "Godfather, The (1972)": 5, "Pulp Fiction (1994)": 4.5, "Fargo (1996)": 4.5, "Goodfellas (1990)": 4.5}}

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Recommend", "What-If simulator", "Data-mining assistant", "Models & insights", "About"])

# ------------------------------------------------------------------ Recommend
with tab1:
    st.subheader("1. Tell us what you liked")
    st.caption("Quick start: load an example taste profile")
    pcols = st.columns(3)
    for pcol, pname in zip(pcols, personas):
        if pcol.button(pname, key="persona_" + pname, use_container_width=True):
            ratings.clear(); name2id = {t: i for t, i in E.titles_sorted}
            for t, v in personas[pname].items():
                if t in name2id: ratings[name2id[t]] = float(v)
            st.rerun()
    if ratings: st.caption("Your ratings (" + str(len(ratings)) + "): " + "; ".join(E.title[m_] + " " + str(v_) for m_, v_ in list(ratings.items())[:8]))
    q = st.text_input("Search a movie title", placeholder="e.g. Matrix, Toy Story, Godfather")
    if q.strip():
        hits = E.find_movie(q.strip(), 8)
        if not hits: st.warning("No movie found with that text. Try a different spelling.")
        else:
            label = st.selectbox("Pick the movie", [h[0] for h in hits]); mid = dict(hits)[label]
            r = st.slider("Your rating", 0.5, 5.0, 4.0, 0.5)
            if st.button("Add rating"): ratings[mid] = r; st.rerun()
    st.subheader("2. Recommendations")
    c1, c2, c3 = st.columns(3)
    model = c1.selectbox("Model", MODELS, help="UserCF had the best ranking quality on the held-out test set")
    n = c2.slider("How many", 5, 20, 10); mc = c3.slider("Minimum ratings a movie must have", 1, 100, 10, help="Movies with very few ratings are unreliable")
    gsel = st.multiselect("Only these genres (optional)", sorted({g for l in E.m.genre_list for g in l}))
    if len(ratings) < 3:
        st.info("Rate at least 3 movies for personalised results. Until then you see the most popular movies (damped average rating).")
        rec = E.recommend("Popularity", ratings, n, min_count=mc, genres=gsel or None); used = "Popularity (not enough ratings: cold start)"
    else:
        rec = E.recommend(model, ratings, n, min_count=mc, genres=gsel or None); used = model
    st.caption(f"Model used: **{used}**")
    if rec.empty: st.warning("No movies match these filters.")
    else:
        st.dataframe(rec[["rank", "title", "genres", "score", "n_ratings", "avg_rating"]].rename(columns={"score": "model score"}), hide_index=True, use_container_width=True)
        l, r_ = st.columns(2)
        with l:
            st.caption("Model score"); st.bar_chart(rec.assign(t=rec.title.str[:32]).set_index("t")["score"])
        with r_:
            st.caption("Genres in the list"); st.bar_chart(E.genre_mix(rec.movieId).head(8))
        if used == "ItemCF" or used == "UserCF":
            with st.expander("Why these? (item-based explanation of the top result)"):
                ex = E.explain(ratings, int(rec.movieId.iloc[0]))
                if ex: st.write(f"**{rec.title.iloc[0]}** is pushed up by: " + "; ".join(f"{t} (similarity {s}, contribution {c:+})" for t, s, c in ex))
                else: st.write("No rated movie is a close neighbour of this title, so the score comes from the movie's overall average.")
    if len(ratings) >= 3:
        g = pd.Series({E.title[i]: v for i, v in ratings.items()})
        sh = {}
        for mid, v in ratings.items():
            for gn in (E.genres_of.get(mid) or []): sh[gn] = sh.get(gn, 0) + 1
        tot = sum(sh.values()) or 1
        cl = pd.read_csv(os.path.join(ROOT, "results", "cluster_profiles.csv")); st.subheader("3. Which audience group are you closest to?")
        prof = pd.read_csv(os.path.join(ROOT, "results", "cluster_centroids.csv"), index_col=0)
        v = pd.Series({gn: sh.get(gn, 0) / tot for gn in prof.columns}); d = ((prof - v) ** 2).sum(axis=1) ** .5; cid = int(d.idxmin())
        row = cl[cl.cluster == cid].iloc[0]
        st.write(f"Closest group: **cluster {cid} ({A.names[cid]})**, over-represented genres: {row.top_genres}. (Distance on genre-share profile; clusters are loose tendencies, silhouette about 0.12.)")

# ------------------------------------------------------------------ What-If
with tab2:
    st.subheader("What-If simulator")
    st.write("Change your ratings or the model settings. The real model runs twice, once on your original inputs and once on the modified ones, and the two lists are compared. "
             "**These are model associations, not causal effects**: changing a rating shows how the model's output changes, not what you would really enjoy.")
    if len(ratings) < 3: st.info("Load an example profile in the Recommend tab or rate at least 3 movies first.")
    else:
        c1, c2, c3 = st.columns(3)
        wm = c1.selectbox("Model", ["UserCF", "ItemCF", "Content (genre)", "Popularity"], key="wm")
        kk = c2.slider("Neighbourhood size k (UserCF only)", 5, 300, 120, key="wk", disabled=(wm != "UserCF"))
        wmc = c3.slider("Minimum ratings per movie", 1, 100, 10, key="wmc")
        st.markdown("**Modified scenario**")
        d1, d2, d3 = st.columns(3)
        with d1:
            ch = st.selectbox("Change the rating of", ["(none)"] + [E.title[i] for i in ratings], key="wch")
            newr = st.select_slider("New rating (0 = remove it)", [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5], value=1, key="wnr")
        with d2:
            addq = st.text_input("Add a hypothetical liked/disliked movie", key="waq"); addr = st.slider("Its rating", 0.5, 5.0, 5.0, 0.5, key="war")
        with d3:
            npw = st.slider("Push toward popular movies (0 = off)", 0.0, 1.0, 0.0, 0.1, key="wpw")
            nk = st.slider("Modified k (UserCF)", 5, 300, 120, key="wnk", disabled=(wm != "UserCF"))
            nmc = st.slider("Modified minimum ratings", 1, 100, wmc, key="wnmc")
        changes = {}
        if ch != "(none)":
            cid_ = [i for i in ratings if E.title[i] == ch][0]; changes[cid_] = None if newr == 0 else float(newr)
        if addq.strip():
            h = E.find_movie(addq.strip(), 1)
            if h: changes[h[0][1]] = addr; st.caption(f"Adding: {h[0][0]} rated {addr}")
            else: st.warning("Hypothetical movie not found.")
        a, b, cmp, ov = E.whatif(wm, dict(ratings), changes, k=kk, min_count=wmc, new_k=nk if wm == "UserCF" else None, new_min_count=nmc, new_popularity_weight=npw if npw > 0 else None)
        st.metric("Overlap of the two top-10 lists (Jaccard)", f"{ov:.0%}")
        L, R = st.columns(2)
        L.markdown("**Original**"); L.dataframe(a[["rank", "title", "score"]], hide_index=True, use_container_width=True)
        R.markdown("**Modified**"); R.dataframe(b[["rank", "title", "score"]], hide_index=True, use_container_width=True)
        st.dataframe(cmp[["title", "rank_original", "rank_modified", "change"]], hide_index=True, use_container_width=True)
        ga, gb = E.genre_mix(a.movieId), E.genre_mix(b.movieId); gm = pd.DataFrame({"original": ga, "modified": gb}).fillna(0).sort_values("original", ascending=False).head(8)
        st.markdown("**Genre mix of the two lists**"); st.bar_chart(gm)
        st.caption(f"Summary: {int((cmp.change=='new').sum())} new, {int((cmp.change=='dropped').sum())} dropped, {int((cmp.change=='up').sum())} moved up, {int((cmp.change=='down').sum())} moved down.")

# ------------------------------------------------------------------ Assistant
def _server_key():
    """Key from Streamlit secrets or the environment (server-side hosting only; never put a key in the static bundle)."""
    try:
        k = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        k = ""
    return k or os.environ.get("GEMINI_API_KEY", "")

with tab3:
    st.subheader("Data-mining assistant bot")
    st.write("Chat about the dataset, the models, the clusters or your recommendations. Every question is first answered by the project's own code "
             "from the data and saved results. With Gemini switched on, Gemini turns that verified answer into a conversational reply, and every number "
             "it writes is checked against the project results; if a number cannot be verified, the verified answer is shown instead.")
    server_key = _server_key()
    with st.expander("Gemini settings", expanded=not server_key):
        if server_key:
            st.success("Gemini is configured on the server."); user_key = ""
        else:
            user_key = st.text_input("Your Gemini API key (optional)", type="password", key="gemini_key",
                                     help="Free key from aistudio.google.com. It stays in this browser tab only and is sent only to Google's Gemini API. "
                                          "Without a key the bot still answers, using the verified assistant.")
        gmodel = st.text_input("Gemini model", value=DEFAULT_MODEL, key="gemini_model")
    bot = GeminiBot(A, api_key=server_key or user_key, model=gmodel)
    st.caption("Mode: **Gemini + verified answers** ✨" if bot.enabled else "Mode: **verified assistant only** 📊 (add a Gemini key above to chat with Gemini)")
    c1, c2 = st.columns([4, 1])
    ex = c1.selectbox("Example questions", ["-"] + A.examples)
    if c2.button("Clear chat", use_container_width=True): st.session_state.chat = []; st.rerun()
    typed = st.chat_input("Ask the assistant bot (English or Arabic)")
    qq = typed or (ex if ex != "-" else None)
    if qq and (not st.session_state.chat or st.session_state.chat[-1]["question"] != qq):
        with st.spinner("Thinking..."):
            st.session_state.chat.append(bot.reply(qq, st.session_state.chat, ratings))
    for turn in st.session_state.chat[-10:]:
        with st.chat_message("user"): st.write(turn["question"])
        with st.chat_message("assistant", avatar="✨" if turn["source"] == "gemini" else "📊"):
            st.write(turn["text"])
            st.caption(f"Evidence: {turn['evidence']}" + (f" · {turn['note']}" if turn["note"] else ""))

# ------------------------------------------------------------------ Models & insights
with tab4:
    st.subheader("Held-out test results (test set opened once)")
    res = A.res.copy(); st.dataframe(res[["RMSE", "MAE", "P", "R", "NDCG", "coverage", "diversity"]].rename(columns={"P": "Precision@10", "R": "Recall@10", "NDCG": "NDCG@10"}).round(3), use_container_width=True)
    st.caption("RMSE/MAE on all test ratings; ranking metrics at K=10 with relevant = rating >= 4, over a candidate pool of movies with >= 10 training ratings. UserCF ranks best, ItemCF predicts ratings best.")
    figs = sorted(os.listdir(os.path.join(ROOT, "figures"))); sel = st.selectbox("Figure", figs); st.image(os.path.join(ROOT, "figures", sel))
    st.dataframe(A.clusters, hide_index=True, use_container_width=True)

with tab5:
    st.markdown("""**What this is.** A MovieLens recommender with five approaches (popularity, genre content, user-based CF, item-based CF, SVD in the notebooks), evaluated on held-out ratings.
**How the app works.** Your ratings are folded into the real fitted models at request time; nothing is pre-computed per user.
**Assistant bot.** Answers are computed by the project code; optional Gemini rewording is checked number by number against the project results.
**Limits.** Small dataset; 62% of movies have fewer than 5 ratings; genre-only content is coarse; model scores are not probabilities; cold-start users get popularity until they rate 3 movies.
See the report and notebooks in the repository for methodology and Future Work.""")

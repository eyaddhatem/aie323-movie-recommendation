"""Builds report/AIE323_Project5_Report_EN.pdf (the 4-page project report).
Run from the repository root after the notebook has written results/ and figures/:   python report/build_report.py
Fill in TEAM below and run it again to put the names in the PDF. Needs reportlab (pip install reportlab).
The results table and the cluster table are read from results/; the other numbers are the notebook's saved outputs (seed 42)."""
import csv, json, os
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

TEAM = ["Aly Aldein Hassan (24100421)", "Yasmine Ahmed (24100664)", "Eyad Hatem (24100507)", "Haneen Ehab (24102094)", "Amir Emil (24100316)", "Youssef Islam Sayeh (24100674)"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = "https://huggingface.co/spaces/eyaddhatem/movie-recommendation-audience-mining"
GIT = "https://github.com/eyaddhatem/aie323-movie-recommendation"
BLUE = colors.HexColor("#1f3a5f")

body = ParagraphStyle("b", fontName="Helvetica", fontSize=9, leading=12, spaceAfter=4)
small = ParagraphStyle("s", parent=body, fontSize=7.6, leading=9.4, spaceAfter=0)
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=17, leading=21, alignment=TA_CENTER, spaceAfter=6)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=BLUE, spaceBefore=8, spaceAfter=4, keepWithNext=1)
h3 = ParagraphStyle("h3", fontName="Helvetica-Bold", fontSize=9.5, leading=12, spaceBefore=4, spaceAfter=3, keepWithNext=1)
P = lambda t, s=body: Paragraph(t, s)


def bullets(items, numbered=False):
    return ListFlowable([ListItem(P(t), leftIndent=12) for t in items], bulletType="1" if numbered else "bullet",
                        start="1" if numbered else None, bulletFontSize=7 if not numbered else 9, leftIndent=12, spaceAfter=4)


def table(rows, widths, head=True, size=7.6):
    st = ParagraphStyle("t", parent=small, fontSize=size, leading=size + 1.8)
    sb = ParagraphStyle("tb", parent=st, fontName="Helvetica-Bold")
    data = [[Paragraph(str(c), sb if head and i == 0 else st) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if head else 0)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa5b1")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8edf3") if head else colors.white),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


def fig(name, width_cm=17.5):
    from reportlab.lib.utils import ImageReader
    path = os.path.join(ROOT, "figures", name); w, h = ImageReader(path).getSize()
    return Image(path, width=width_cm * cm, height=width_cm * cm * h / w)


# ---------- numbers read from results/ ----------
res = {m: json.load(open(os.path.join(ROOT, "results", f"test_{m}.json"))) for m in ["UserCF", "ItemCF", "SVD", "Popularity", "Content"]}
f3 = lambda x: f"{x:.3f}"
result_rows = [["Model", "RMSE", "MAE", "P@10", "R@10", "NDCG@10", "Coverage", "Diversity"]] + [
    [m, f3(r["RMSE"]), f3(r["MAE"]), f3(r["P"]), f3(r["R"]), f3(r["NDCG"]), f3(r["coverage"]), f"{r['diversity']:.2f}"] for m, r in res.items()]
names = {"0": "Classic / documentary", "1": "Romance / feel-good", "2": "Action / sci-fi / thriller", "3": "Family / animation / fantasy"}
cluster_rows = [["Cluster", "Users", "Mean rating", "Over-represented genres (lift vs all users)"]] + [
    [f"{c['cluster']} {names[c['cluster']]}", str(int(float(c["users"]))), f"{float(c['mean_rating']):.2f}", c["top_genres"]]
    for c in csv.DictReader(open(os.path.join(ROOT, "results", "cluster_profiles.csv")))]


def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica", 7.5)
    canvas.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"Page {doc.page}"); canvas.restoreState()


s = []
s += [P("Movie Recommendation &amp; Audience Mining", h1),
      P("AIE323 Data Mining, Project 5 · MovieLens ml-latest-small · Team: " + ", ".join(TEAM)),
      P(f"Live app: {APP} · Repository: {GIT}"),
      P("<b>Source of numbers.</b> Every number in this report comes from one run of the shipped notebook (<i>AIE323_Project5_Full.ipynb</i>, "
        "seed 42, scikit-learn 1.7.2). Its saved outputs and the files in <i>results/</i> are the same numbers; the results tables below are read "
        "straight from <i>results/</i>. A fresh run from an empty folder on another machine (14 Dec 2026) finished without errors and gave the same "
        "headline numbers; only the genre content model (NDCG@10 0.020 instead of 0.019) and two coverage values moved in the third decimal, "
        "from floating-point differences between machines. An earlier Colab-saved run showed the same small difference for the content model.")]

s += [P("1. Problem and dataset", h2),
      P("We build recommenders and audience segments from MovieLens ml-latest-small (GroupLens): 100,836 ratings, 610 users, 9,724 movies, "
        "ratings 0.5 to 5 in half stars, plus genres and tags. Every user has at least 20 ratings, it fits similarity-based models and free "
        "hosting, and it is still 98.3% sparse, which is the real recommender problem. There is no single target column: for rating prediction "
        "the target is the rating, and for ranking a held-out movie is relevant when the user rated it 4 or higher. Larger MovieLens versions are the scale-up path.")]

s += [P("2. Data understanding: what the plots show", h2), bullets([
    "Ratings skew positive (mean 3.50; 4.0 most common; 48.2% are 4 or above), so “always predict 3.5” is a strong RMSE baseline and 4+ is a sensible “relevant” threshold.",
    "A few users dominate: the top 10% of users give 47.7% of ratings (median user 70.5 ratings). We average ranking metrics per user so heavy users do not dominate.",
    "<b>Outliers:</b> 12 of 610 users (2%) have more than 1,000 ratings and hold 18.4% of all ratings; the heaviest has 2,698 (2.7%). 10 users have a mean rating "
    "below 2.5 and 14 above 4.5 (user means 1.27 to 5.00). No invalid values (0 ratings outside 0.5 to 5). We keep all rows (they are real behaviour), centre "
    "ratings per user, and check below that removing the 7 heaviest users does not change the model order.",
    "Long tail: the median movie has 3 ratings, 62% have fewer than 5, so raw means are noisy and we use damped means and similarity shrinkage.",
    "Niche genres rate higher (Film-Noir 3.92, Documentary 3.80 vs Horror 3.26): self-selected audiences. Genres overlap heavily (Drama+Comedy 1,013 movies), which limits a genre-only model.",
    "Tags are too sparse (58 users) to use; time has no clean trend, so we split randomly per user and flag temporal splits as the first future-work item."])]

s += [P("3. Method", h2),
      P("<b>Preparation.</b> No missing ratings and no duplicate (user, movie) pairs, so nothing is dropped. Genres are encoded multi-hot (19 columns), "
        "IDs become matrix positions in a sparse user-item matrix, ratings are mean-centred per user (UserCF, SVD) or per movie (ItemCF), and the "
        "genre-share features are z-scored before clustering so big genres do not dominate the distances."),
      P("<b>Leakage-safe split:</b> per-user random 70/10/20 (70,579 / 10,093 / 20,164 ratings, seed 42). Means, similarities and genre profiles use "
        "training rows only; hyperparameters are tuned on validation; final models are refit on train+val and the test split is opened once. "
        "Relevant = test rating 4 or above; ranking candidates are movies with at least 10 training ratings the user has not rated. Ranking metrics "
        "are averaged over 597 test users with K=10; RMSE and MAE are pooled over test ratings. Models: user-based CF (cosine on mean-centred "
        "ratings, shrinkage 10, k=120), item-based CF (k=300, shrinkage 25), biased SVD (10 factors), damped popularity (baseline), and a genre "
        "content model (TF-IDF genre vectors, baseline). K-means on z-scored genre shares clusters users."),
      P("<b>Tuning (validation only).</b> ItemCF k: RMSE 0.8848 (50), 0.8696 (100), 0.8620 (200), 0.8577 (300), 0.8516 (500). It is still falling "
        "at 500, so the final k=300 is not the optimum of this grid; we kept it (chosen earlier, models already evaluated) and list a larger k as "
        "future work. ItemCF shrinkage 5 to 100 spans only 0.8598 to 0.8561. SVD factors 2/5/10/20/30/50: RMSE 0.8626/0.8613/0.8585/0.8590/0.8592/0.8601; "
        "NDCG@10 is flat (0.074 to 0.075) from 10 factors up. ItemCF ranking damping lam 0/0.5/1.5/3/8: NDCG@10 0.0149/0.0530/0.0578/0.0586/0.0551 "
        "(1.5 used, within 0.001 of the best)."),
      fig("17_tuning_itemcf_svd.png")]

s += [P("4. Results (held-out test)", h2), table(result_rows, [2.4, 1.6, 1.6, 1.6, 1.6, 1.8, 1.8, 1.8]), Spacer(1, 5), bullets([
    "Rating accuracy: ItemCF best (0.866), SVD 0.877, UserCF 0.888; all beat popularity (0.976) and content (0.936). CF differences are small.",
    "Ranking: UserCF is clearly best (NDCG@10 0.195, about 2x popularity 0.096). ItemCF (0.093) only ties popularity. Best RMSE is not best ranking.",
    "Damping: ranking by raw predicted rating gave NDCG about 0.001 because rarely rated movies with extreme predictions flood the list. On the same "
    "candidate pool, UserCF validation NDCG@10 is 0.0011 without damping, 0.1158 with lam=3, and 0.0048 with only the 10-rating minimum. Rating and "
    "ranking are therefore tuned separately (lam=1 for RMSE, 3 for ranking).",
    "Diversity and coverage: UserCF reaches 8.8% of the catalog vs 2.0% for popularity. The genre model covers 81% of movies but is homogeneous (diversity 0.21) and ranks worst.",
    "Cold start: a new user gets damped popularity until 3 ratings; movies with no ratings need content; the 10-rating candidate minimum keeps unproven movies out of top-10 lists.",
    "Honesty note: one split, one seed, 597 users; gaps below about 0.01 NDCG are not reliable."])]

s += [P("5. Error analysis (test)", h2), bullets([
    "User activity: light users (20 to 50 ratings) have RMSE 0.92 to 0.94 for CF models (popularity 1.008) vs 0.84 to 0.86 above 250 ratings. ItemCF is best from 51 ratings up; SVD is best for the lightest group.",
    "Movie popularity: movies with under 5 training ratings: 0.99 to 1.05 (ItemCF worst, 1.049); with 100+ ratings: 0.78 to 0.82. The long tail is the main weakness.",
    "Genre: Crime (0.81) is easiest; Horror hardest (1.01 to 1.03), then Comedy (0.90 to 0.93). ItemCF is best in 12 of 13 genres shown.",
    "Ranking by activity (UserCF vs popularity): UserCF wins in every group (NDCG 0.137 vs 0.049 for 20 to 50 ratings; 0.413 vs 0.263 above 250). NDCG rises with "
    "activity while recall@10 falls (0.159 to 0.077), so higher NDCG for heavy users does not mean they are served better.",
    "Outliers: without the 7 heaviest users pooled RMSE rises slightly (UserCF 0.900, ItemCF 0.874, SVD 0.889, popularity 0.984); the model order is unchanged."]),
    fig("18_error_analysis.png")]

s += [P("6. Audience clustering and dimensions", h2),
      P("K-means on z-scored genre-share vectors (train + validation ratings only). Silhouette is low (0.118 at k=4; 0.128 at k=2); Ward linkage scored "
        "lower at every k from 2 to 8. We use k=4 for interpretability."),
      table(cluster_rows, [4.2, 1.3, 1.8, 10.2]), Spacer(1, 5),
      P("<b>PCA before clustering.</b> 2 components keep 42.9% of the variance, 5 keep 65.0%, 9 are needed for 80%, 12 for 90% (of 19). Agreement with the "
        "full-feature clusters (ARI) is 0.43 (2 comps), 0.81 (3), 0.82 (5), 0.49 (8), 0.92 (10): not monotonic. Silhouette in the reduced space looks higher "
        "for few components (0.31 with 2) only because the space is smaller; in the full space it is 0.11 to 0.12 throughout. We keep the full 19 features; "
        "PCA with 10 components gives nearly the same segments if a cheaper input is needed.")]

s += [P("7. Deployed app and bonus features", h2),
      P("The public app (Hugging Face static Space) runs the real models in the browser (stlite): pick or search movies, rate them or load an example "
        "profile, and get live recommendations from UserCF, ItemCF, genre or popularity, with charts, a “why these?” explanation and input checks "
        "(unknown titles, fewer than 3 ratings falls back to popularity, filters that match nothing). It also places the visitor in the closest audience "
        "group with the same z-scored genre-share features k-means used, so inference matches training (a test checks that this reproduces the k-means "
        "label of all 610 users). First load takes 15 to 40 seconds; the notebook checks that the Space answers without login (HTTP 200)."),
      P("<b>Bonus 1, assistant bot.</b> Answers only from project data and saved result files and prints its evidence. Checked against the results: best "
        "NDCG@10 UserCF 0.195, ItemCF RMSE 0.866, best-rated genre Film-Noir 3.92, 6,074 movies with fewer than 5 ratings, Toy Story 215 ratings (mean 3.92), "
        "horror is most over-represented in cluster 2. It refuses off-topic questions and says so when asked about models we did not train. With an optional "
        "Gemini key, Gemini rewords the verified answer; every number in its reply is checked against the results, otherwise the verified answer is shown."),
      P("<b>Bonus 2, What-If simulator</b> (sci-fi profile, UserCF): adding family favourites keeps 82% of the top 10, changing The Matrix from 5 to 1 star "
        "keeps 25%, k=10 with a popularity push keeps 67%; the app shows both lists, rank changes and the genre mix. These are model predictions, not causal effects."),
      P("<b>Testing.</b> 33 unit tests pass (leakage-free split, metrics, model maths, What-If, recommendations, assistant answers recomputed from the raw "
        "files, app cluster placement, Gemini bot with a fake Gemini, static build), and a browser test clicks through the running app (28 checks).")]

s += [P("8. Five insights", h2), bullets([
    "<b>The best rating predictor is not the best ranker.</b> ItemCF has the lowest RMSE (0.866) but its NDCG@10 (0.093) only ties damped popularity (0.096); "
    "UserCF has a worse RMSE (0.888) but the best NDCG@10 (0.195, about 2x popularity). Choose the model by the product goal (predict a star rating vs fill a top-10 list).",
    "<b>Damping decides ranking quality.</b> Without damping the top-10 is flooded by rarely rated movies with extreme predictions: UserCF validation NDCG@10 is "
    "0.0011 without damping and 0.1158 with lam=3 (same pool); ItemCF goes from 0.0149 to 0.0586. The 10-rating candidate minimum alone does not fix it (0.0048). "
    "Shrinking by neighbour support is worth more than any model change we tested.",
    "<b>The long tail and light users are where models fail.</b> RMSE for movies with fewer than 5 ratings is 0.99 to 1.05 against 0.78 to 0.82 for movies with "
    "100 or more; light users (20 to 50 ratings) have 0.92 to 0.94 against 0.84 to 0.86 for heavy users. Average metrics hide this.",
    "<b>Audience segments are tendencies, not clean groups.</b> K-means silhouette is only 0.118 at k=4, PCA shows no elbow (9 components for 80% of the variance) "
    "and the segments are not stable in 2 or 8 components. Still, the four groups (classic/documentary 131 users, romance/feel-good 154, action/sci-fi/thriller 236, "
    "family/animation 89) are interpretable and usable for audience-level recommendations if presented as tendencies.",
    "<b>Popularity is a strong, hard-to-beat baseline for coverage, and personalisation costs diversity of exposure.</b> Damped popularity reaches NDCG@10 0.096 "
    "with 2.0% catalog coverage; UserCF reaches 0.195 with 8.8%. The genre content model covers 81% of the catalog but ranks worst (0.019) with the most "
    "homogeneous lists (diversity 0.21). Better accuracy and wider exposure are not yet achieved together."], numbered=True)]

s += [KeepTogether([P("9. Limitations and future work (prioritized)", h2), P("Limitations, most important first", h3), bullets([
    "<b>Random per-user split, not temporal.</b> Our scores are probably optimistic compared with a time-ordered evaluation, because the model sees later ratings "
    "of the same user. This can change the model ranking, so it affects every conclusion above.",
    "<b>One split, one seed, 597 test users.</b> Gaps below about 0.01 NDCG and about 0.005 RMSE are not reliable; no confidence intervals were computed.",
    "<b>Small, popularity-skewed data (610 users, 98.3% sparse).</b> Tail movies and light users have too little signal (error analysis); the best model on this "
    "data may not be the best on larger data.",
    "<b>Offline metrics only.</b> NDCG on held-out ratings measures agreement with what users already watched, not usefulness or novelty; no online test was run.",
    "<b>Weak cluster structure and genre-only features.</b> Silhouette about 0.12; actors, directors, plot and tags are ignored (tags cover only 58 users).",
    "<b>Hyperparameters not fully tuned.</b> ItemCF k=300 is not the validation optimum (k=500 is 0.006 RMSE better) and grids were one-dimensional.",
    "<b>Browser deployment.</b> The app fits the models in the browser: 15 to 40 s start-up, it serves one user at a time and does not learn from new ratings."], numbered=True)])]

fw = [["#", "Improvement", "Why", "How", "Metric that proves it"],
      ["1", "Temporal split and rolling evaluation", "Limitation 1: remove optimism, match real use",
       "Sort each user's ratings by timestamp, train on the past, test on the last 20%, repeat for 3 cut points",
       "NDCG@10 and RMSE per model compared with the random-split numbers (UserCF 0.195 / 0.888); report the drop and whether the model order changes"],
      ["2", "Repeat over seeds with confidence intervals; larger ItemCF k grid", "Limitations 2 and 6: know which gaps are real",
       "10 random splits, bootstrap over users, extend ItemCF k to 500 and 800",
       "95% interval of the NDCG@10 and RMSE differences between models; an ItemCF validation RMSE below 0.8516 would confirm k was too small"],
      ["3", "Hybrid CF + content/tags (SVD with genre features or LightFM)", "Limitation 3: cold-start items and light users are the weakest segments",
       "Add genre and tag vectors to the item factors; fall back to content when neighbour support is low",
       "RMSE and NDCG@10 in the weakest cells of the error analysis (movies under 5 ratings: 0.99 to 1.05; users with 20 to 50 ratings: 0.92 to 0.94)"],
      ["4", "Diversity-aware re-ranking (MMR)", "Insight 5: UserCF covers 8.8% of the catalog",
       "Re-rank the top 50 by relevance minus similarity to chosen items; tune the weight on validation",
       "Intra-list diversity and coverage up while NDCG@10 stays within 5% of 0.195"],
      ["5", "Larger data (ml-1m, ml-25m) with implicit ALS", "Limitation 3: stabilise neighbours and clusters",
       "Train ALS (implicit library), keep UserCF as the baseline", "NDCG@10 vs UserCF on the same temporal split, plus training time and memory"],
      ["6", "Online evaluation in the app", "Limitation 4: offline scores do not show usefulness",
       "Log thumbs-up and clicks, run an A/B test of UserCF vs SVD", "Thumbs-up rate and click-through, with a significance test"],
      ["7", "Server-side deployment", "Limitation 7", "Pre-fit models, serve behind an API", "Start-up time and concurrent users supported"]]
s += [KeepTogether([P("Future work: why, how, and the metric that proves it", h3), table(fw, [0.6, 3.4, 3.2, 4.8, 5.5])]), Spacer(1, 8),
      P(f"<b>Deliverables.</b> Notebook <i>AIE323_Project5_Full.ipynb</i> (single notebook, Run all on Colab, about 10 minutes); code in <i>src/</i>, app in "
        f"<i>app/</i>, tests in <i>tests/</i>; slides in <i>slides/</i>; demo video <i>demo/AIE323_Project5_Demo.mp4</i>. Repository: {GIT}. Live app: {APP}. "
        "Data: GroupLens MovieLens ml-latest-small, https://grouplens.org/datasets/movielens/.")]

out = os.path.join(ROOT, "report", "AIE323_Project5_Report_EN.pdf")
SimpleDocTemplate(out, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.4 * cm, bottomMargin=1.6 * cm,
                  title="Movie Recommendation & Audience Mining", author="", subject="AIE323 Project 5 report").build(s, onFirstPage=footer, onLaterPages=footer)
print("wrote", out)
